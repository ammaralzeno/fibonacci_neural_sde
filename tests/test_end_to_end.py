"""Protocol checks: leakage boundaries, mixtures, unchanged forward paths and artifacts."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.neural_SDE.end_to_end.config import configuration
from experiments.neural_SDE.end_to_end.data import origins, sde_dataset, balanced_training
from experiments.neural_SDE.end_to_end.measurements import (
    build_tables, confusion_metrics, event_gate_summary, holm, measure_path,
)
from experiments.neural_SDE.end_to_end.pipeline import generate_origin, generator_config, load_generator
from experiments.neural_SDE.trainer_cfg.neural_SDE.US_Stocks import get_trainer_cfg
from amgm.models.neural_SDE.runner import NeuralSDERunner
from amgm.models.mlp import NeuralSDEMLP, PatchNeuralSDETransformer


def prices():
    dates = pd.bdate_range("2014-12-31", "2020-12-31")
    values = 40 * np.exp(np.cumsum(np.random.default_rng(91).normal(0, .008, len(dates))))
    return pd.DataFrame(dict(IssueId="stock", Date=dates, ClAdjLoc=values))


def test_report_csv_stock_ids_preserve_leading_zeros(tmp_path):
    from experiments.neural_SDE.end_to_end.report import read

    rows = pd.DataFrame({"issue_id": ["00123001", "26448501C"],
                         "diagnostic_origin": [True, True]})
    for name in ["events", "path_metrics"]:
        rows.to_csv(tmp_path / f"{name}.csv", index=False)
        assert read(tmp_path, name).issue_id.tolist() == rows.issue_id.tolist()


def test_chronological_targets_and_complete_generation_futures():
    cfg = configuration({"num_stocks": 1, "issue_ids": ["stock"]}, smoke=True)
    frame = prices()
    train, validation, membership = sde_dataset(frame, ["stock"], cfg)
    assert membership.query("split == 'train'").target_date.max() <= cfg["train_end"]
    assert membership.query("split == 'validation'").target_date.min() > cfg["train_end"]
    assert not set(train.indices) & set(validation.indices)
    for origin in origins(frame, cfg, "train", 32):
        assert origin["dates"][-1] <= cfg["train_end"]
        assert len(origin["history"]) == 252 and len(origin["future"]) == 33
    assert all(o["dates"][1] > cfg["validation_end"] for o in origins(frame, cfg, "test", 32))


def test_balanced_share_and_no_silent_budget_reduction():
    class Samples:
        targets = np.repeat([0, 1, 2], 20)
        def __len__(self):
            return self.targets.size
        def __getitem__(self, i):
            return self.targets[i]
    real, synthetic = Samples(), Samples()
    ds = balanced_training(real, synthetic, .5, 60, 7)
    indices = np.asarray(ds.indices)
    assert len(indices) == 60 and (indices >= len(real)).sum() == 30
    assert np.bincount([ds[i] for i in range(len(ds))]).tolist() == [20, 20, 20]
    assert ds.indices == balanced_training(real, synthetic, .5, 60, 7).indices
    larger_pool = Samples()
    larger_pool.targets = np.repeat([0, 1, 2], 100)
    larger = balanced_training(real, larger_pool, .5, 60, 7)
    assert [i for i in ds.indices if i < len(real)] == [i for i in larger.indices if i < len(real)]
    with pytest.raises(ValueError, match="Insufficient class"):
        balanced_training(real, synthetic, .5, 300, 7)


def test_observer_does_not_change_model_or_rollout_and_preserves_contributions(tmp_path):
    torch.manual_seed(12)
    runner = NeuralSDERunner(**get_trainer_cfg()).eval()
    before = deepcopy(runner.state_dict())
    cfg = configuration({"num_stocks": 1, "issue_ids": ["stock"]}, smoke=True)
    origin = origins(prices(), cfg, "train", 32)[0]
    payload = generate_origin(runner, origin, 2, 4, tmp_path / "paths.npz")
    cached = generate_origin(runner, origin, 2, 4, tmp_path / "paths.npz")
    for key in payload:
        np.testing.assert_array_equal(payload[key], cached[key])
    from experiments.neural_SDE.generate_samples import _rollout_sde
    history = origin["history"]
    low, scale = history.min(), np.ptp(history)
    batch = dict(price_window=torch.from_numpy(np.repeat(((history-low)/scale)[None], 2, 0)),
                 sample_min=torch.full((2, 1), float(low)), sample_range=torch.full((2, 1), float(scale)))
    expected, gates, mu, sigma = _rollout_sde(runner, batch, 32, 1., 4)
    np.testing.assert_array_equal(payload["prices"], expected)
    np.testing.assert_array_equal(payload["gates"][:, :-1], gates)
    np.testing.assert_allclose((gates * payload["expert_mu"]).sum(-1), mu[..., 0] / payload["rolling_range"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose((gates * payload["expert_sigma"] ** 2).sum(-1), (sigma[..., 0]/payload["rolling_range"])**2, rtol=1e-4, atol=1e-6)
    for key, value in runner.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert payload["gates"].shape == (2, 33, 3)


@pytest.mark.parametrize("legacy", [False, True])
def test_saved_temperature_restored_without_changing_schedule(tmp_path, legacy):
    cfg = get_trainer_cfg()
    cfg.update(gate_temperature_max=5., gate_temperature_min=.5, gate_temperature_decay_steps=800)
    runner = NeuralSDERunner(**cfg)
    runner.temperature_scheduler.current_step = 400
    runner.model.gate_temperature = runner.temperature_scheduler.step()
    checkpoint = dict(hyper_parameters=dict(runner.hparams), state_dict=runner.state_dict())
    runner.on_save_checkpoint(checkpoint)
    if legacy:
        checkpoint["temperature_scheduler"].pop("applied_temperature")
    path = tmp_path / "model.ckpt"
    torch.save(checkpoint, path)
    restored = load_generator(path)
    expected = runner.temperature_scheduler.step() if legacy else runner.model.gate_temperature
    assert restored.model.gate_temperature == expected
    assert restored.temperature_scheduler.current_step == 401


def test_metrics_keep_label_order_and_invalid_path_coverage():
    metrics, cm = confusion_metrics([0, 0, 1, 2], [0, 1, 1, 2])
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert metrics["accuracy"] == .75
    row, events, *_ = measure_path([5, -1, 3], np.linspace(1, 5, 252), {"source": "synthetic"})
    assert not row["positive_finite"] and not events and "mean_return" not in row
    np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])


def test_config_rejects_leaky_or_ambiguous_settings():
    with pytest.raises(ValueError, match="Require start"):
        configuration({"train_end": "2019-01-01"})
    with pytest.raises(ValueError, match="divisible"):
        configuration({"classifier_samples": 61})
    with pytest.raises(ValueError, match="Unsafe"):
        configuration({"variants": {"baseline": {}, "../escape": {}}})


@pytest.mark.parametrize("variant,architecture", [("MLP", NeuralSDEMLP), ("PatchTST", PatchNeuralSDETransformer)])
def test_generator_baselines_remain_compatible(variant, architecture, tmp_path):
    _, params = generator_config(configuration(), variant)
    runner = NeuralSDERunner(**params).eval()
    assert isinstance(runner.model, architecture)
    study = configuration({"num_stocks": 1, "issue_ids": ["stock"]}, smoke=True)
    origin = origins(prices(), study, "train", 32)[0]
    payload = generate_origin(runner, origin, 1, 17, tmp_path / "baseline.npz")
    assert payload["prices"].shape == (1, 33)
    assert payload["gates"].shape == (1, 33, 3)
    assert "expert_mu" not in payload


@pytest.mark.parametrize("variant,gate_inputs,feature_set,width", [
    ("baseline", "h", "price_v1", 0),
    ("baseline_gate_features", "features", "price_v1", 14),
    ("regional_variance_gate_features", "features", "price_v1", 14),
    ("regional_variance_vol_only", "features", "vol_only", 2),
    ("regional_variance_h_plus_features", "h+features", "price_v1", 14),
])
def test_gate_settings_survive_checkpoint_and_rollout(variant, gate_inputs, feature_set, width, tmp_path):
    cfg = configuration()
    _, params = generator_config(cfg, variant)
    runner = NeuralSDERunner(**params).eval()
    checkpoint = dict(hyper_parameters=dict(runner.hparams), state_dict=runner.state_dict())
    runner.on_save_checkpoint(checkpoint)
    path = tmp_path / "model.ckpt"
    torch.save(checkpoint, path)
    restored = load_generator(path)
    assert (restored.model.gate_inputs, restored.model.gate_feature_set) == (gate_inputs, feature_set)
    assert len(restored.model.gate_feature_names) == width
    origin = origins(prices(), cfg, "test", 32)[0]
    original = generate_origin(runner, origin, 2, 4, tmp_path / "original.npz")
    reloaded = generate_origin(restored, origin, 2, 4, tmp_path / "restored.npz")
    np.testing.assert_array_equal(original["gates"], reloaded["gates"])
    np.testing.assert_array_equal(original["prices"], reloaded["prices"])


def test_gate_event_alignment_uses_only_pre_outcome_weights(tmp_path):
    rows = []
    for iid in ["00123001", "26448501C"]:
        for event, gate in zip(["Bounce", "Break", "Hover"], np.eye(3)):
            for offset, weights in [(-1, gate), (0, 1 - gate)]:
                rows.append(dict(variant="baseline", generator_seed=1, horizon=100, source="real", issue_id=iid,
                                 event=event, offset=offset, **dict(zip(["p_bounce", "p_break", "p_hover"], weights))))
    pd.DataFrame(rows).to_csv(tmp_path / "event_gate_alignment.csv", index=False)
    summary = event_gate_summary(tmp_path, configuration(smoke=True))
    assert summary.events.tolist() == [2, 2, 2]
    assert summary.contrast_stocks.tolist() == [2, 2, 2]
    assert summary.matching_gate_lift.tolist() == [1., 1., 1.]


def test_tables_do_not_treat_mc_replicas_as_additional_real_futures(tmp_path):
    cfg = configuration({"generator_seeds": [1], "variants": {"baseline": {}, "better": {}},
                         "bootstrap_samples": 20}, smoke=True)
    def tables(folder, copies):
        folder.mkdir()
        rows, events, runs, confusion = [], [], [], []
        for variant in cfg["variants"]:
            dest = folder / variant / "seed_1"
            dest.mkdir(parents=True)
            pd.DataFrame([{"epoch": 0, "train/loss_sde_epoch": 1}]).to_csv(dest / "loss_history.csv", index=False)
            runs.append(dict(variant=variant, generator_seed=1, classifier_seed=1, synthetic_share=.5,
                             train_accuracy=.7, accuracy=.6, balanced_accuracy=.6, macro_f1=.6))
            for a in range(3):
                for p in range(3):
                    confusion.append(dict(variant=variant, synthetic_share=.5, actual=a, predicted=p,
                                          percent=100 if a == p else 0))
            for iid in ["a", "b"]:
                for source, count in [("real", 1), ("synthetic", 2 * copies)]:
                    for path in range(count):
                        identity = dict(variant=variant, generator_seed=1, horizon=32, issue_id=iid,
                                        origin_date="2018-01-02", source=source, path_id=path)
                        rows.append(dict(identity, positive_finite=True,
                                         mean_return=1 if variant == "baseline" and source == "synthetic" else 0))
                        events.append(dict(identity, event="Bounce", level=1 if variant == "baseline" and source == "synthetic" else 0))
        pd.DataFrame(rows).to_csv(folder / "path_metrics.csv", index=False)
        pd.DataFrame(events).to_csv(folder / "events.csv", index=False)
        pd.DataFrame(runs).to_csv(folder / "classifier_runs.csv", index=False)
        pd.DataFrame(confusion).to_csv(folder / "classifier_confusions.csv", index=False)
        build_tables(folder, cfg)
        return pd.read_csv(folder / "table1_fibonacci_js.csv"), pd.read_csv(folder / "quality_summary.csv")
    original, quality = tables(tmp_path / "original", 1)
    replicated, _ = tables(tmp_path / "replicated", 2)
    pd.testing.assert_frame_equal(original, replicated)
    assert original.query("variant == 'baseline' and event == 'Bounce'").js_distance.item() == 1
    assert original.query("variant == 'better' and event == 'Bounce'").js_distance.item() == 0
    assert quality.query("variant == 'baseline' and metric == 'mean_return'").absolute_error.item() == 1
    assert pd.read_csv(tmp_path / "original/table2_classification.csv").accuracy_mean.tolist() == [60., 60.]
