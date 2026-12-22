"""Train (or reuse) the generators compared in this analysis.

Mirrors `end_to_end.pipeline.train_generator` (same configuration builder, data split, callbacks and checkpoint
rule) and additionally keeps one checkpoint per epoch, so the gate can be evaluated on test data as it trains.
"""
import json
from pathlib import Path
import re
import shutil

import pandas as pd
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from amgm.models.neural_SDE.runner import NeuralSDERunner
from experiments.neural_SDE.end_to_end.pipeline import LossHistory, generator_config, load_generator, loader, sha256
from experiments.neural_SDE.gating_diagnostics.collection import GatingDiagnostics, write_manifest

load_model = load_generator  # restores the trained gate temperature (generate_samples does not: known issue G7)


def run_dir(s, variant, seed):
    return Path(s["output_dir"]) / variant / f"seed_{seed}"


def _epoch(path):
    return int(re.search(r"epoch=(\d+)", Path(path).name).group(1))


def train_variant(variant, seed, prep, s, force=False):
    """Train one variant/seed unless a verified run already exists; return its summary."""
    folder = run_dir(s, variant, seed)
    complete = folder / "generator.json"
    if complete.exists() and not force:
        summary = json.loads(complete.read_text())
        if Path(summary["checkpoint"]).exists() and sha256(summary["checkpoint"]) == summary["sha256"]:
            return summary
        raise ValueError(f"Cached checkpoint missing or changed; rerun with force=True: {folder}")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    cfg = prep.cfg
    seed_everything(seed, workers=True)
    architecture, params = generator_config(cfg, variant)
    params["run_cfg"].update(rng_seed=seed, max_epochs=cfg["generator_epochs"])
    params["dset_cfg"].update(start_date=cfg["start"], end_date=cfg["validation_end"],
                              issue_ids=sorted(set(prep.train.dataset.issue_ids)), max_windows_per_issue=None)
    best = ModelCheckpoint(dirpath=folder / "checkpoints", monitor="val/loss_sde", mode="min",
                           filename="best-{epoch:02d}", save_top_k=1)
    every_epoch = ModelCheckpoint(dirpath=folder / "checkpoints" / "epochs", filename="{epoch:02d}",
                                  save_top_k=-1, every_n_epochs=1)
    callbacks = [best, every_epoch, LossHistory(folder / "loss_history.csv"),
                 GatingDiagnostics(folder / "gating", seed, params, prep.train, prep.validation)]
    runner = NeuralSDERunner(**params)
    trainer = Trainer(max_epochs=cfg["generator_epochs"], accelerator="cpu", devices=1,
                      logger=CSVLogger(folder, name="logs", version="generator"), callbacks=callbacks,
                      enable_progress_bar=False, enable_model_summary=False, deterministic=True,
                      num_sanity_val_steps=0)
    trainer.fit(runner, loader(prep.train, cfg["batch_size"], True, seed), loader(prep.validation, cfg["batch_size"]))
    selected = Path(best.best_model_path).resolve()
    epochs = sorted((folder / "checkpoints" / "epochs").glob("*.ckpt"), key=_epoch)
    summary = dict(
        variant=variant, seed=seed, architecture=architecture, checkpoint=str(selected), sha256=sha256(selected),
        best_epoch=_epoch(selected), selected_val_loss_sde=float(best.best_model_score),
        epoch_checkpoints=[str(p.resolve()) for p in epochs],
        train_windows=len(prep.train), validation_windows=len(prep.validation),
        generator_stocks=sorted(set(prep.train.dataset.issue_ids)),
        price_period=[cfg["start"], cfg["validation_end"]], configuration=params)
    write_manifest(complete, summary)
    return summary


def describe_model(summary):
    """Read the gate settings back from the checkpoint itself (it is self-describing)."""
    runner = load_model(summary["checkpoint"])
    model = runner.model
    return dict(gate_reg_mode=runner.gate_reg_mode, gate_inputs=model.gate_inputs,
                gate_feature_set=model.gate_feature_set if model.gate_inputs != "h" else "-",
                gate_input_width=model.gate_head.fc_gate.in_features,
                restored_gate_temperature=float(model.gate_temperature))


def ensure_trained(prep, s, variants=None, seeds=None, force=False):
    """Train every missing variant/seed and return one row per run."""
    variants = variants or list(prep.cfg["variants"])
    seeds = seeds or prep.cfg["generator_seeds"]
    rows = []
    for variant in variants:
        for seed in seeds:
            summary = train_variant(variant, seed, prep, s, force=force)
            history = pd.read_csv(run_dir(s, variant, seed) / "loss_history.csv")
            final = history.dropna(subset=["val/loss_sde"]).iloc[-1]
            rows.append(dict(variant=variant, seed=seed, best_epoch=summary["best_epoch"],
                             best_val_loss_sde=summary["selected_val_loss_sde"],
                             final_val_loss_sde=float(final["val/loss_sde"]),
                             **describe_model(summary), checkpoint=summary["checkpoint"],
                             epoch_checkpoints=summary["epoch_checkpoints"]))
    return pd.DataFrame(rows)


def training_logs(runs, s):
    """Concatenate per-epoch losses, Exp 1 gate statistics and per-batch gate traces for all runs."""
    losses, epochs, batches, changes = [], [], [], []
    for row in runs.itertuples():
        folder = run_dir(s, row.variant, row.seed)
        tag = dict(variant=row.variant, seed=row.seed)
        losses.append(pd.read_csv(folder / "loss_history.csv").assign(**tag))
        epochs.append(pd.read_csv(folder / "gating" / "epoch_metrics.csv").assign(**tag))
        batches.append(pd.read_csv(folder / "gating" / "training_batches.csv").assign(**tag))
        change_file = folder / "gating" / "assignment_changes.csv"
        if change_file.exists():
            changes.append(pd.read_csv(change_file).assign(**tag))
    return dict(loss=pd.concat(losses, ignore_index=True), epoch=pd.concat(epochs, ignore_index=True),
                batch=pd.concat(batches, ignore_index=True),
                change=pd.concat(changes, ignore_index=True) if changes else pd.DataFrame())
