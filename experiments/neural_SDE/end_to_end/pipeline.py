"""Input -> unchanged SDE -> synthetic prices -> unchanged classifier -> evaluation."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightning import Callback, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from amgm.models.mlp import NeuralSDEMoE, NeuralSDEMLP, PatchNeuralSDETransformer
from amgm.models.neural_SDE.runner import NeuralSDERunner
from amgm.models.linear_trend.runner import LinearTrendRunner
from amgm.utils.common import sanity_check_path
from experiments.neural_SDE.trainer_cfg.neural_SDE.US_Stocks import get_trainer_cfg as sde_config
from experiments.neural_SDE.trainer_cfg.classification.US_Stocks import get_trainer_cfg as classifier_config
from experiments.neural_SDE.gating_diagnostics.collection import GatingDiagnostics, write_manifest
from experiments.neural_SDE.gating_diagnostics.statistics import window_features, PROBS
from experiments.neural_SDE.gating_diagnostics.temporal import origin_seed
from .data import load_input, select_cohorts, sde_dataset, origins, classifier_dataset, balanced_training
from .measurements import measure_path, confusion_metrics, build_tables


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def loader(dataset, batch, shuffle=False, seed=1):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


class LossHistory(Callback):
    def __init__(self, path):
        self.path, self.rows = Path(path), []

    def on_train_epoch_end(self, trainer, pl_module):
        row = {"epoch": trainer.current_epoch}
        for key, value in trainer.callback_metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                row[key] = value.detach().cpu().item()
        row["gate_temperature"] = float(getattr(pl_module.model, "gate_temperature", 1.))
        # A value logged as entropy_term may be diagnostic only for other reward modes.
        row["gate_reg_mode"] = pl_module.gate_reg_mode
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)


class MeasurementSink:
    """Bound memory by writing trajectory measurements as each origin completes."""
    def __init__(self, path, columns):
        self.stream = Path(path).open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=columns)
        self.writer.writeheader()

    def append(self, rows):
        self.writer.writerows(rows)

    def close(self):
        self.stream.close()


def generator_config(cfg, variant):
    params = sde_config()
    overrides = deepcopy(cfg["variants"][variant])
    architecture = overrides.pop("architecture", "MoE")
    overrides.pop("comparison_baseline", None)
    classes = {"MoE": NeuralSDEMoE, "MLP": NeuralSDEMLP, "PatchTST": PatchNeuralSDETransformer}
    if architecture not in classes:
        raise ValueError(f"Unknown architecture {architecture}")
    model = params["model_cfg"]
    model.update(_target_=classes[architecture], hidden_sizes=cfg["hidden_sizes"])
    gate_options = ("gate_inputs", "gate_feature_set", "gate_feature_options")
    for key in gate_options:
        dotted = f"model_cfg.{key}"
        if architecture == "MoE":
            model[key] = overrides.pop(dotted, model[key])
        else:
            model.pop(key, None)
    unknown = set(overrides) - set(params)
    if unknown:
        raise ValueError(f"Unknown runner overrides for {variant}: {sorted(unknown)}")
    if "model_cfg" in overrides:
        # Preserve existing full model overrides while also accepting the upstream dotted gate settings.
        model.update(overrides.pop("model_cfg"))
        if architecture != "MoE" and any(key in model for key in gate_options):
            raise ValueError(f"Gate input settings require a MoE architecture: {variant}")
    params.update(overrides)
    params.update(compile_model=False, checkpoint_monitor="val/loss_sde")
    return architecture, params


def train_generator(root, cfg, variant, seed, train, validation):
    folder = root / variant / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "generator.json"
    if complete.exists():
        saved = json.loads(complete.read_text())
        checkpoint = Path(saved["checkpoint"])
        if not checkpoint.exists() or sha256(checkpoint) != saved["sha256"]:
            raise ValueError(f"Cached generator checkpoint is missing or changed: {checkpoint}")
        return checkpoint
    seed_everything(seed, workers=True)
    architecture, params = generator_config(cfg, variant)
    params["run_cfg"].update(rng_seed=seed, max_epochs=cfg["generator_epochs"])
    params["dset_cfg"].update(start_date=cfg["start"], end_date=cfg["validation_end"],
                              issue_ids=sorted(set(train.dataset.issue_ids)), max_windows_per_issue=None)
    checkpoint = ModelCheckpoint(dirpath=folder / "checkpoints", monitor="val/loss_sde", mode="min",
                                 filename="best-{epoch:02d}", save_top_k=1)
    callbacks = [checkpoint, LossHistory(folder / "loss_history.csv")]
    if architecture == "MoE":
        callbacks.append(GatingDiagnostics(folder / "gating", seed, params, train, validation))
    runner = NeuralSDERunner(**params)
    trainer = Trainer(max_epochs=cfg["generator_epochs"], accelerator="cpu", devices=1,
                      logger=CSVLogger(folder, name="logs", version="generator"), callbacks=callbacks,
                      enable_progress_bar=False, deterministic=True, num_sanity_val_steps=0)
    trainer.fit(runner, loader(train, cfg["batch_size"], True, seed), loader(validation, cfg["batch_size"]))
    selected = Path(checkpoint.best_model_path).resolve()
    if not selected.exists():
        raise RuntimeError("Generator training did not produce a best checkpoint")
    write_manifest(complete, dict(checkpoint=str(selected), sha256=sha256(selected), architecture=architecture,
                                 selected_validation_nll=float(checkpoint.best_model_score), configuration=params))
    return selected


def load_generator(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    params = dict(checkpoint["hyper_parameters"], compile_model=False)
    runner = NeuralSDERunner(**params)
    runner.load_state_dict(checkpoint["state_dict"], strict=True)
    # Restore the existing saved schedule; no change to the gate or its schedule formula.
    runner.on_load_checkpoint(checkpoint)
    return runner.eval()


class ExpertObserver:
    """Forward hooks capture actual expert outputs without participating in inference."""
    def __init__(self, runner):
        self.runner, self.raw, self.handles = runner, {}, []
        self.features, self.expert_mu, self.expert_sigma = [], [], []
        self.is_moe = isinstance(runner.model, NeuralSDEMoE)
        if self.is_moe:
            for name in ["mu_bounce_head", "mu_break_head", "mu_hover_head",
                         "sigma_bounce_head", "sigma_break_head", "sigma_hover_head"]:
                def capture(module, args, out, name=name):
                    self.raw[name] = out.detach()
                self.handles.append(getattr(runner.model, name).register_forward_hook(capture))

    def __call__(self, x, f):
        out = self.runner(x, f)
        self.features.append(f.detach().cpu().numpy())
        if self.is_moe:
            closest = f.gather(1, f.abs().argmin(1, keepdim=True))
            bs = torch.where(closest == 0, torch.ones_like(closest), closest.sign())
            velocity = x[:, -1:] - x[:, -2:-1]
            vs = torch.where(velocity == 0, torch.ones_like(velocity), velocity.sign())
            mu = torch.cat([bs * F.softplus(self.raw["mu_bounce_head"]),
                            vs * F.softplus(self.raw["mu_break_head"]),
                            .05 * torch.tanh(self.raw["mu_hover_head"])], 1)
            sigma = torch.cat([F.softplus(self.raw["sigma_bounce_head"]) + .001,
                               F.softplus(self.raw["sigma_break_head"]) + .001,
                               .001 + .02 * torch.sigmoid(self.raw["sigma_hover_head"])], 1)
            torch.testing.assert_close((out[2] * mu).sum(1, keepdim=True), out[0])
            torch.testing.assert_close((out[2] * sigma.square()).sum(1, keepdim=True).sqrt(), out[1])
            self.expert_mu.append(mu.cpu().numpy())
            self.expert_sigma.append(sigma.cpu().numpy())
        return out

    def close(self):
        for handle in self.handles:
            handle.remove()


def generate_origin(runner, origin, count, seed, output):
    if output.exists():
        with np.load(output, allow_pickle=False) as cached:
            return {key: cached[key] for key in cached.files}
    # Import lazily: the legacy module sets its own thread defaults at import.
    from experiments.neural_SDE.generate_samples import _rollout_sde
    history = origin["history"]
    x, *_ = window_features(history[None])
    low, scale = history.min(), max(float(np.ptp(history)), 1e-8)
    batch = dict(price_window=torch.from_numpy(np.repeat(x, count, axis=0)),
                 sample_min=torch.full((count, 1), float(low)), sample_range=torch.full((count, 1), scale))
    observer = ExpertObserver(runner)
    try:
        prices, gates, mu, sigma = _rollout_sde(observer, batch, origin["horizon"], runner.default_dt, seed)
    finally:
        observer.close()
    raw_windows = np.lib.stride_tricks.sliding_window_view(np.r_[history[:-1], origin["future"]], 252).copy()
    rx, rf, *_ = window_features(raw_windows)
    with torch.inference_mode():
        real_gates = runner(torch.from_numpy(rx), torch.from_numpy(rf))[2].numpy()
        reconstructed = batch["price_window"].numpy() * scale + low
        terminal = np.concatenate([reconstructed, prices[:, 1:]], 1)[:, -252:]
        tx, tf, *_ = window_features(terminal)
        terminal_gate = runner(torch.from_numpy(tx), torch.from_numpy(tf))[2].numpy()
    gates = np.concatenate([gates, terminal_gate[:, None]], 1)
    raw = np.concatenate([reconstructed, prices[:, 1:]], axis=1)
    rolling = np.lib.stride_tricks.sliding_window_view(raw, 252, axis=1)[:, :-1]
    payload = dict(prices=prices, gates=gates, real_gates=real_gates, drift=mu, diffusion=sigma,
                   history=history, real_future=origin["future"], dates=np.asarray(origin["dates"], dtype=str),
                   features=np.stack(observer.features, 1),
                   rolling_range=np.maximum(np.ptp(rolling, axis=-1), 1e-8),
                   rolling_min=rolling.min(axis=-1),
                   sanity_valid=np.array([bool(np.isfinite(p).all() and sanity_check_path(p)) for p in prices]),
                   gate_temperature=np.array(float(getattr(runner.model, "gate_temperature", 1.))),
                   master_seed=np.array(seed, dtype=np.int64))
    if observer.is_moe:
        payload.update(expert_mu=np.stack(observer.expert_mu, 1), expert_sigma=np.stack(observer.expert_sigma, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    return payload


def vasicek(origin, count, seed):
    rng = np.random.default_rng(seed)
    low, scale = origin["history"].min(), float(np.ptp(origin["history"]))
    result = np.empty((count, origin["horizon"] + 1), np.float32)
    result[:, 0] = (origin["history"][-1] - low) / scale
    phi = np.exp(-.015)
    std = .015 * np.sqrt((1 - phi ** 2) / (.03))
    for t in range(origin["horizon"]):
        result[:, t + 1] = .5 + (result[:, t] - .5) * phi + std * rng.standard_normal(count)
    return result * scale + low


def classifier_prediction(runner, dataset, batch_size):
    truth, prediction, probabilities = [], [], []
    runner.eval()
    with torch.inference_mode():
        for batch in loader(dataset, batch_size):
            out = runner.predict_step(batch, 0)
            truth.extend(out["targets"].numpy())
            prediction.extend(out["y_pred"].numpy())
            probabilities.extend(out["p_pred"].numpy())
    return np.asarray(truth), np.asarray(prediction), np.asarray(probabilities)


def classify(folder, cfg, real, synthetic, validation, test, seed, share, identity):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        result = json.loads((folder / "result.json").read_text())
        if sha256(result["checkpoint"]) != result["checkpoint_sha256"] or sha256(folder / "test_predictions.npz") != result["predictions_sha256"]:
            raise ValueError(f"Cached classifier artifacts changed: {folder}")
        return result
    seed_everything(seed, workers=True)
    training = balanced_training(real, synthetic, share, cfg["classifier_samples"], seed)
    np.savez_compressed(folder / "training_membership.npz", indices=training.indices,
                        real_count=len(real), synthetic_count=len(synthetic) if synthetic is not None else 0)
    params = classifier_config()
    params["run_cfg"].update(rng_seed=seed, max_epochs=cfg["classifier_epochs"])
    params["sched_cfg"]["step_size"] = cfg["classifier_epochs"]
    runner = LinearTrendRunner(**params)
    checkpoint = ModelCheckpoint(dirpath=folder / "checkpoints", monitor="val/acc", mode="max",
                                 filename="best-{epoch:02d}", save_top_k=1)
    trainer = Trainer(max_epochs=cfg["classifier_epochs"], accelerator="cpu", devices=1,
                      logger=CSVLogger(folder, name="logs", version="classifier"), callbacks=[checkpoint],
                      enable_progress_bar=False, deterministic=True, num_sanity_val_steps=0)
    trainer.fit(runner, loader(training, 200, True, seed), loader(validation, 200))
    saved = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
    runner.load_state_dict(saved["state_dict"], strict=True)
    y, pred, prob = classifier_prediction(runner, test, 200)
    measures, cm = confusion_metrics(y, pred)
    ty, tp, _ = classifier_prediction(runner, training, 200)
    train_metrics, _ = confusion_metrics(ty, tp)
    np.savez_compressed(folder / "test_predictions.npz", targets=y, predictions=pred, probabilities=prob,
                        issue_ids=np.asarray(test.issue_ids, dtype=str), dates=np.asarray(test.test_dates, dtype=str))
    result = dict(identity, classifier_seed=seed, synthetic_share=share, **measures,
                  train_accuracy=train_metrics["accuracy"], train_examples=len(training), test_examples=len(test),
                  checkpoint=str(Path(checkpoint.best_model_path).resolve()), confusion=cm.tolist(),
                  checkpoint_sha256=sha256(checkpoint.best_model_path),
                  predictions_sha256=sha256(folder / "test_predictions.npz"))
    write_manifest(folder / "result.json", result)
    return result


def run(root, cfg, resume=False, preflight=False):
    from .paper_comparison import paper_reference
    paper_reference(cfg)  # Check the optional matched reference before any expensive work.
    for variant in cfg["variants"]:
        generator_config(cfg, variant)
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    if root.exists() and not resume:
        raise FileExistsError(f"Use a fresh output directory or --resume: {root}")
    root.mkdir(parents=True, exist_ok=True)
    source_paths = ["amgm/models/mlp.py", "amgm/models/neural_SDE/runner.py",
                    "amgm/models/neural_SDE/gate_features.py",
                    "amgm/models/neural_SDE/gate_regularizers.py", "amgm/data/linear_trend.py",
                    "amgm/models/linear_trend/runner.py", "experiments/neural_SDE/generate_samples.py",
                    "experiments/neural_SDE/fibonacci_state_detection.py"]
    source_paths += [str(p) for p in Path(__file__).parent.glob("*.py")]
    hashes = {str(p): sha256(p) for p in source_paths}
    if not cfg["issue_ids"] and cfg.get("protocol") != "paper_comparable":
        hashes[str(cfg["universe_path"])] = sha256(cfg["universe_path"])
    data_hash = sha256(cfg["data_path"])
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["configuration"] != cfg or old["source_hashes"] != hashes or old["input_sha256"] != data_hash:
            raise ValueError("Resume refused: configuration, implementation or input data changed")
    manifest = dict(status="running", configuration=cfg, source_hashes=hashes, input_sha256=data_hash,
                    runtime=dict(python=platform.python_version(), torch=torch.__version__),
                    protocol=cfg.get("protocol", "chronological"),
                    protocol_notes=(
                        ("All-eligible-stock extension: cohort counts exceed the PDF profile. "
                         if cfg.get("cohort_scope") == "all" else
                         "PDF-comparable published budgets: generator 50 stocks/random 80-20 historical windows; downstream 500-stock test/60k training samples. ")
                        + "Classifier validation is an explicit "
                        "20% stock holdout within pre-2018 data because the PDF does not specify it. "
                        + ("Historical statistical evaluation uses the training period. "
                           if cfg["statistics_period"] == "train" else "Trajectory evaluation uses later real futures. ")
                        + "Exact paper stock IDs, seeds and classifier validation are unavailable."
                        if cfg.get("protocol") == "paper_comparable" else
                        "Chronological train/validation/test; existing gate and classifier unchanged"),
                    uncertainty="stock-cluster intervals conditional on trained models; seed variation separate; common-date dependence not modeled",
                    table1="base-2 JS distance across seven levels conditional on event type; not regime probabilities",
                    validity="numerically valid paths used for fidelity; sanity filter only for classifier export; all attempts retained",
                    vasicek="fixed paper parameters, exact OU discretization; not refitted")
    write_manifest(manifest_path, manifest)
    sinks = {}
    try:
        # Import before selecting the experiment thread count; legacy import sets defaults.
        from experiments.neural_SDE.generate_samples import _rollout_sde  # noqa: F401
        torch.set_num_threads(cfg["threads"])
        seed_everything(cfg["cohort_seed"], workers=True)
        frame, ids, excluded = load_input(cfg)
        frame.to_parquet(root / "input_prices.parquet", index=False)
        excluded.to_csv(root / "input_exclusions.csv", index=False)
        manifest["issue_ids"] = ids
        stock_cohorts = select_cohorts(frame, ids, cfg)
        manifest["stock_cohorts"] = stock_cohorts
        write_manifest(manifest_path, manifest)
        pd.DataFrame([dict(role=role, issue_id=iid) for role, members in stock_cohorts.items()
                      for iid in members]).to_csv(root / "stock_cohorts.csv", index=False)
        generator_frame = frame[frame.IssueId.isin(stock_cohorts["generator"])]
        train, validation, membership = sde_dataset(generator_frame, stock_cohorts["generator"], cfg)
        membership.to_csv(root / "generator_split.csv", index=False)
        real_train = classifier_dataset(frame, stock_cohorts["classifier_train"], cfg, "train")
        classifier_val = classifier_dataset(frame, stock_cohorts["classifier_validation"], cfg, "validation")
        classifier_test = classifier_dataset(frame, stock_cohorts["classifier_test"], cfg, "test")
        for name, ds in [("train", real_train), ("validation", classifier_val), ("test", classifier_test)]:
            pd.DataFrame(dict(issue_id=ds.issue_ids, date=ds.test_dates, target=ds.targets.reshape(-1))).to_csv(
                root / f"classifier_{name}_cohort.csv", index=False)
        capacities = pd.DataFrame([dict(label=label, real_available=int((real_train.targets.reshape(-1) == label).sum()),
                                       required_real_only=cfg["classifier_samples"] // 3) for label in range(3)])
        capacities.to_csv(root / "classifier_capacity.csv", index=False)
        if (capacities.real_available < capacities.required_real_only).any():
            raise ValueError("Real-only classifier budget is infeasible before generator fitting: "
                             + capacities.to_json(orient="records"))
        coverage, classifier_runs = [], []
        identity_columns = ["variant", "generator_seed", "horizon", "issue_id", "origin_date", "source", "path_id", "diagnostic_origin"]
        dummy = dict(zip(identity_columns, ["baseline", 1, 32, "stock", "2000-01-01", "real", -1, True]))
        full_row = measure_path(np.linspace(2, 3, 33), np.linspace(1, 2, 252), dummy,
                                np.full((33, 3), 1/3))[0]
        schemas = {
            "path_metrics": list(full_row),
            "events": identity_columns + ["event", "level", "entry", "output", "exit", "confirmation"],
            "dwells": identity_columns + ["expert", "start", "end", "duration", "left_censored", "right_censored", "interior"],
            "gate_steps": identity_columns + ["step", "distance", "movement", "level", *PROBS],
            "event_gate_alignment": identity_columns + ["event", "offset", *PROBS],
            "expert_contributions": [k for k in identity_columns if k != "source"] + ["expert", "mean_absolute_drift_contribution", "mean_variance_contribution"],
        }
        sinks = {name: MeasurementSink(root / f"{name}.csv", columns) for name, columns in schemas.items()}
        evaluation_name = "statistics" if cfg.get("protocol") == "paper_comparable" else "test"
        cohorts = {h: origins(generator_frame, cfg, evaluation_name, h) for h in cfg["horizons"]}
        training_origins = origins(generator_frame, cfg, "train", min(cfg["horizons"]))
        diagnostic_origins = set()
        for h, cohort in cohorts.items():
            for iid in stock_cohorts["generator"]:
                choices = [o for o in cohort if o["issue_id"] == iid]
                take = np.linspace(0, len(choices)-1, min(len(choices), cfg["test_origins_per_stock"]), dtype=int)
                diagnostic_origins.update((iid, choices[i]["origin_date"], h) for i in take)
        cohort_rows = []
        for split, sets in [("train", {min(cfg["horizons"]): training_origins}), (evaluation_name, cohorts)]:
            for h, cohort in sets.items():
                for origin in cohort:
                    cohort_rows.append(dict(split=split, issue_id=origin["issue_id"], origin_date=origin["origin_date"],
                                            horizon=h, last_date=origin["dates"][-1],
                                            table1_origin=split != "train" and (origin["issue_id"], origin["origin_date"], h) in diagnostic_origins))
        pd.DataFrame(cohort_rows).to_csv(root / "generation_cohort.csv", index=False)
        manifest["prepared_counts"] = dict(generator_stocks=len(stock_cohorts["generator"]),
            classifier_train_stocks=len(stock_cohorts["classifier_train"]),
            classifier_validation_stocks=len(stock_cohorts["classifier_validation"]),
            classifier_test_stocks=len(stock_cohorts["classifier_test"]),
            generator_train_windows=len(train), generator_validation_windows=len(validation),
            real_classifier_pool=len(real_train), classifier_test_samples=len(classifier_test),
            financial_origins=sum(map(len, cohorts.values())), table1_origins=len(diagnostic_origins))
        if preflight:
            manifest.update(status="prepared", classifier_capacity=capacities.to_dict("records"))
            write_manifest(manifest_path, manifest)
            return manifest_path

        def record(prices, origin, identity, probabilities=None):
            row, es, ds, gs, ss = measure_path(prices, origin["history"], identity, probabilities,
                                              diagnostics=identity["diagnostic_origin"])
            for name, content in [("path_metrics", [row]), ("events", es), ("dwells", ds),
                                  ("gate_steps", gs), ("event_gate_alignment", ss)]:
                sinks[name].append(content)

        for seed in cfg["generator_seeds"]:
            for variant in cfg["variants"]:
                print(f"Generator {variant}, seed {seed}", flush=True)
                checkpoint = train_generator(root, cfg, variant, seed, train, validation)
                runner = load_generator(checkpoint)
                is_moe = isinstance(runner.model, NeuralSDEMoE)
                synthetic_frames = []
                folder = root / variant / f"seed_{seed}"
                for ordinal, origin in enumerate(training_origins):
                    payload = generate_origin(runner, origin, cfg["paths_per_origin"],
                                              origin_seed(seed, origin["issue_id"], origin["origin_date"]),
                                              folder / "training_paths" / f"origin_{ordinal:05d}.npz")
                    for path, valid in enumerate(payload["sanity_valid"]):
                        if valid:
                            # Omit the real seed endpoint: 100% synthetic classifier inputs contain only generated prices.
                            synthetic_frames.append(pd.DataFrame(dict(
                                IssueId=f"{origin['issue_id']}_synthetic_{ordinal}_{path}",
                                Date=origin["dates"][1:], ClAdjLoc=payload["prices"][path, 1:])))
                if not synthetic_frames:
                    raise ValueError(f"{variant} produced no sanity-valid classifier training paths")
                synthetic_frame = pd.concat(synthetic_frames, ignore_index=True)
                synthetic_frame.Date = pd.to_datetime(synthetic_frame.Date)
                synthetic_frame.to_csv(folder / "synthetic_training.csv", index=False)
                synthetic_ds = classifier_dataset(synthetic_frame, sorted(synthetic_frame.IssueId.unique()), cfg, "train")
                for horizon, cohort in cohorts.items():
                    for ordinal, origin in enumerate(cohort):
                        output = folder / "test_paths" / f"h{horizon}_origin_{ordinal:05d}.npz"
                        payload = generate_origin(runner, origin, cfg["paths_per_origin"],
                                                  origin_seed(seed, origin["issue_id"], origin["origin_date"]), output)
                        identity = dict(variant=variant, generator_seed=seed, horizon=horizon,
                                        issue_id=origin["issue_id"], origin_date=origin["origin_date"],
                                        diagnostic_origin=(origin["issue_id"], origin["origin_date"], horizon) in diagnostic_origins)
                        record(origin["future"], origin, dict(identity, source="real", path_id=-1),
                               payload["real_gates"] if is_moe else None)
                        for p, prices in enumerate(payload["prices"]):
                            record(prices, origin, dict(identity, source="synthetic", path_id=p),
                                   payload["gates"][p] if is_moe else None)
                            if is_moe and identity["diagnostic_origin"]:
                                pi = payload["gates"][p, :-1]
                                for k, expert in enumerate(PROBS):
                                    sinks["expert_contributions"].append([dict(identity, path_id=p, expert=expert,
                                        mean_absolute_drift_contribution=float(np.abs(pi[:, k] * payload["expert_mu"][p, :, k]).mean()),
                                        mean_variance_contribution=float((pi[:, k] * payload["expert_sigma"][p, :, k] ** 2).mean()))])
                        coverage.append(dict(identity, attempted=len(payload["prices"]),
                                             positive_finite=int(sum(np.isfinite(p).all() and (p > 0).all() for p in payload["prices"])),
                                             sanity_valid=int(payload["sanity_valid"].sum()), gate_temperature=float(payload["gate_temperature"])))
                        if variant == "baseline":
                            vid = dict(identity, variant="Vasicek")
                            record(origin["future"], origin, dict(vid, source="real", path_id=-1))
                            for p, prices in enumerate(vasicek(origin, cfg["paths_per_origin"],
                                                              origin_seed(seed, origin["issue_id"], origin["origin_date"]))):
                                record(prices, origin, dict(vid, source="synthetic", path_id=p))
                for share in cfg["synthetic_shares"]:
                    if share == 0 and (variant != "baseline" or seed != cfg["generator_seeds"][0]):
                        continue
                    for classifier_seed in cfg["classifier_seeds"]:
                        name = variant if share else "real_only"
                        identity = dict(variant=name, generator_seed=seed)
                        dest = root / "classifiers" / name / f"generator_{seed}" / f"share_{share:g}" / f"seed_{classifier_seed}"
                        classifier_runs.append(classify(dest, cfg, real_train, synthetic_ds if share else None,
                                                        classifier_val, classifier_test, classifier_seed, share, identity))
        for sink in sinks.values():
            sink.close()
        pd.DataFrame(coverage).to_csv(root / "coverage.csv", index=False)
        pd.DataFrame([{k: v for k, v in row.items() if k != "confusion"} for row in classifier_runs]).to_csv(root / "classifier_runs.csv", index=False)
        confusion_rows = []
        for row in classifier_runs:
            cm = np.asarray(row["confusion"])
            for a in range(3):
                for p in range(3):
                    confusion_rows.append({**{k: row[k] for k in ["variant", "generator_seed", "classifier_seed", "synthetic_share"]},
                                           "actual": a, "predicted": p, "count": int(cm[a, p]),
                                           "percent": float(100 * cm[a, p] / cm[a].sum()) if cm[a].sum() else np.nan})
        pd.DataFrame(confusion_rows).to_csv(root / "classifier_confusions.csv", index=False)
        build_tables(root, cfg)
        from .report import render
        render(root)
        manifest.update(status="complete", report="index.html", measurements="measurements.zip", variants=list(cfg["variants"]),
                        classifier_runs=len(classifier_runs), generation_origins=len(cohort_rows))
        write_manifest(manifest_path, manifest)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_manifest(manifest_path, manifest)
        raise
    finally:
        for sink in sinks.values():
            sink.close()
    return root / "index.html"
