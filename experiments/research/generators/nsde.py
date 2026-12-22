"""The Fibonacci Neural SDE as a generator: trained once per seed, single-asset or joint."""
import json
import logging
from pathlib import Path

import numpy as np
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from amgm.data.neural_SDE import NeuralSDESample
from amgm.data.neural_SDE_multi import (
    MultiAssetNeuralSDESample, _fib_features_multi, _increment_correlation, _min_max_normalize_multi,
)
from amgm.models.neural_SDE.checkpoints import load_runner
from amgm.models.neural_SDE.gate_config import GATE_PRESETS
from amgm.models.neural_SDE.multi_runner import MultiAssetNeuralSDERunner
from amgm.models.neural_SDE.runner import NeuralSDERunner
from experiments.neural_SDE.end_to_end.pipeline import LossHistory
from experiments.neural_SDE.generate_samples import _rollout_sde
from experiments.neural_SDE.generate_samples_multi import _rollout_sde_multi
from experiments.neural_SDE.gating_diagnostics.collection import write_manifest
from experiments.neural_SDE.trainer_cfg.neural_SDE import US_Stocks, US_Stocks_Multi
from experiments.research.generators.base import Rollout

log = logging.getLogger(__name__)


class _Windows(Dataset):
    """Normalised windows of (T, N) prices whose target day has an index in ``targets``."""

    def __init__(self, prices, targets, lookback, joint):
        prices = prices.astype(np.float32)
        windows = np.stack([prices[t - lookback:t] for t in targets])
        x, target, low, span = _min_max_normalize_multi(windows, np.stack([prices[t] for t in targets]))
        features, levels = _fib_features_multi(x)
        self.increment_correlation = _increment_correlation(x, target) if joint else None
        fields = [x, target, low, span, features, levels]
        if not joint:  # one sample per asset and day
            fields = [np.swapaxes(x, 1, 2).reshape(-1, lookback), *(v.reshape(-1, 1) for v in (target, low, span)),
                      *(v.reshape(-1, v.shape[-1]) for v in (features, levels))]
        self.fields = [torch.from_numpy(np.ascontiguousarray(v)) for v in fields]
        self.sample = MultiAssetNeuralSDESample if joint else NeuralSDESample

    def __len__(self):
        return len(self.fields[0])

    def __getitem__(self, index):
        return self.sample(*(v[index] for v in self.fields), test_dates="", issue_ids="")


class NeuralSDE:
    """joint=False trains one network on the pooled assets and gives every asset its own noise."""

    conditional = True

    def __init__(self, cfg, folder, joint=True, use_context=True, learn_corr=True):
        self.cfg, self.folder, self.joint = cfg, Path(folder), joint
        self.switches = dict(use_context=use_context, learn_corr=learn_corr) if joint else {}
        self.runner = None

    def _build(self, training, seed):
        cfg = self.cfg
        params = GATE_PRESETS[cfg.gate].apply((US_Stocks_Multi if self.joint else US_Stocks).get_trainer_cfg())
        params["model_cfg"].update(lookback_window=cfg.lookback, hidden_sizes=list(cfg.hidden_sizes), **self.switches)
        if self.joint:
            # Training windows only, so that R does not start from later data
            params["model_cfg"].update(n_assets=len(cfg.universe), corr_init=training.increment_correlation.tolist())
        params["run_cfg"].update(rng_seed=seed, max_epochs=cfg.epochs, batch_size=cfg.batch_size)
        params["dset_cfg"].update(issue_ids=list(cfg.universe), lookback_window=cfg.lookback,
                                  start_date=cfg.periods.start, end_date=cfg.periods.validation_end)
        params.update(compile_model=False, checkpoint_monitor="val/loss_sde")
        return (MultiAssetNeuralSDERunner if self.joint else NeuralSDERunner)(**params)

    def fit(self, train, validation, *, seed):
        folder = self.folder / f"seed_{seed}"
        done = folder / "fit.json"
        if not done.exists():
            self._train(folder, train, validation, seed)
        self.runner, _ = load_runner(folder / json.loads(done.read_text())["checkpoint"])

    def _train(self, folder, train, validation, seed):
        cfg, prices = self.cfg, np.concatenate([train, validation])
        training = _Windows(prices, range(cfg.lookback, len(train)), cfg.lookback, self.joint)
        selection = _Windows(prices, range(max(cfg.lookback, len(train)), len(prices)), cfg.lookback, self.joint)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.ckpt"):  # left by an interrupted run
            old.unlink()
        seed_everything(seed, workers=True, verbose=False)
        runner = self._build(training, seed)
        best = ModelCheckpoint(folder, "best-{epoch:02d}", monitor="val/loss_sde", mode="min", save_top_k=1)
        trainer = Trainer(max_epochs=cfg.epochs, accelerator="cpu", devices=1, logger=False, deterministic=True,
                          enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
                          callbacks=[best, EarlyStopping("val/loss_sde", mode="min", patience=4),
                                     LossHistory(folder / "loss_history.csv")])
        order = torch.Generator().manual_seed(seed)
        trainer.fit(runner, DataLoader(training, cfg.batch_size, shuffle=True, generator=order),
                    DataLoader(selection, cfg.batch_size))
        checkpoint = Path(best.best_model_path)
        gate = GATE_PRESETS[cfg.gate]
        temperature = load_runner(checkpoint)[0].model.gate_temperature
        if gate.gate_temperature_decay_steps and temperature > gate.gate_temperature_min:
            log.warning("Seed %s: the selected model has gate temperature %.2f, because the schedule needs %s training "
                        "steps to reach %.2f and training ran for %s", seed, temperature,
                        gate.gate_temperature_warmup_steps + gate.gate_temperature_decay_steps,
                        gate.gate_temperature_min, trainer.global_step)
        write_manifest(folder / "fit.json", dict(
            checkpoint=checkpoint.name, validation_nll=float(best.best_model_score), training_steps=trainer.global_step,
            gate_temperature=temperature, training_windows=len(training), validation_windows=len(selection)))

    def sample(self, history, horizon, n_paths, *, seed):
        window = torch.from_numpy(np.repeat(history[None].astype(np.float32), n_paths, axis=0))
        if self.joint:
            batch = {"price_window_original": window}
            return Rollout(*_rollout_sde_multi(self.runner, batch, horizon, 1., seed, return_gates=True))
        assets = history.shape[1]
        window = window.transpose(1, 2).reshape(n_paths * assets, -1)
        low, high = window.amin(1, keepdim=True), window.amax(1, keepdim=True)
        span = (high - low).clamp_min(1e-8)
        batch = dict(price_window=(window - low) / span, sample_min=low, sample_range=span)
        prices, gates, *_ = _rollout_sde(self.runner, batch, horizon, 1., seed)
        prices[:, 0] = window[:, -1]  # undo rounding of the normalisation
        return Rollout(prices.reshape(n_paths, assets, -1).swapaxes(1, 2),
                       gates.reshape(n_paths, assets, horizon, -1).swapaxes(1, 2))
