"""Pin configurations, loss terms and rollouts, so that refactoring cannot change results unnoticed.

The values in reference_behaviour.json were recorded with the code of main at ff7a56f.
After an intended change, rewrite them with `python tests/test_reference_behaviour.py` and explain it in the PR.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from amgm.models.mlp import NeuralSDEMoE
from amgm.models.mlp_multi import NeuralSDEMoEMultiAsset
from amgm.models.neural_SDE.multi_runner import MultiAssetNeuralSDERunner
from amgm.models.neural_SDE.runner import NeuralSDERunner
from amgm.utils import _to_json_safe
from experiments.neural_SDE.end_to_end.config import DEFAULTS, configuration
from experiments.neural_SDE.end_to_end.pipeline import generator_config
from experiments.neural_SDE.generate_samples import _rollout_sde
from experiments.neural_SDE.generate_samples_multi import _rollout_sde_multi
from experiments.neural_SDE.trainer_cfg.neural_SDE import US_Stocks, US_Stocks_Multi

REFERENCE = Path(__file__).with_name("reference_behaviour.json")
MODES = ("entropy", "adaptive_entropy", "regional_variance", "mutual_info")
TERMS = ("loss", "sde_loss", "gate_reg_term", "entropy_term", "balance_term", "mean_entropy", "mean_pi_var")
BATCH, WINDOW, ASSETS = 6, 252, 3


def resolved_configs():
    configs = {f"single/{name}": generator_config(configuration(), name)[1] for name in DEFAULTS["variants"]}
    for name in US_Stocks_Multi.GATE_VARIANTS:
        configs[f"joint/{name}"] = US_Stocks_Multi.apply_gate_variant(US_Stocks_Multi.get_trainer_cfg(), name)
    for params in configs.values():
        params["dset_cfg"].pop("dset_path")  # depends on the checkout
    return json.loads(json.dumps(_to_json_safe(configs)))


def prices():
    steps = np.random.default_rng(0).normal(0, .02, (BATCH, WINDOW + 1, ASSETS))
    return (50 * np.exp(steps.cumsum(1))).astype(np.float32)


def make_runner(joint, mode="entropy"):
    params = (US_Stocks_Multi if joint else US_Stocks).get_trainer_cfg()
    params.update(gate_reg_mode=mode, entropy_beta=.7, expert_balance_lambda=.3, compile_model=False)
    model = dict(params["model_cfg"], hidden_sizes=[8, 4], gate_inputs="h+features",
                 _target_=NeuralSDEMoEMultiAsset if joint else NeuralSDEMoE)
    if joint:
        model.update(n_assets=ASSETS, corr_init=(np.eye(ASSETS) * .5 + .5).tolist())
    torch.manual_seed(0)
    return (MultiAssetNeuralSDERunner if joint else NeuralSDERunner)(**dict(params, model_cfg=model)).eval()


def make_batch(joint):
    raw = prices()
    low = raw[:, :-1].min(1, keepdims=True)
    scale = np.ptp(raw[:, :-1], axis=1, keepdims=True)
    x = torch.from_numpy((raw - low) / scale)
    levels = torch.tensor([0, .236, .382, .5, .618, .786, 1.])
    features = x[:, -2, :, None] - levels
    if joint:
        return SimpleNamespace(price_window=x[:, :-1], nxt_price=x[:, -1], features=features, fib_levels=None)
    return SimpleNamespace(price_window=x[:, :-1, 0], nxt_price=x[:, -1:, 0], features=features[:, 0], fib_levels=None)


def loss_terms(joint, mode):
    with torch.no_grad():
        out = make_runner(joint, mode)._compute_loss(make_batch(joint))
    return {name: float(out[name]) for name in TERMS} | {"pi_mean": out["pi_mean"].tolist()}


def rollout(joint):
    window = torch.from_numpy(prices()[:, :-1])
    runner = make_runner(joint)
    if joint:
        return _rollout_sde_multi(runner, {"price_window_original": window}, 5, 1., 7)[:, 1:].tolist()
    window = window[..., 0]
    low, scale = window.amin(1, keepdim=True), window.amax(1, keepdim=True) - window.amin(1, keepdim=True)
    batch = dict(price_window=(window - low) / scale, sample_min=low, sample_range=scale)
    paths, gates, *_ = _rollout_sde(runner, batch, 5, 1., 7)
    return [paths[:, 1:].tolist(), gates.tolist()]


def observe():
    names = {"single": False, "joint": True}
    return dict(configs=resolved_configs(), rollouts={k: rollout(v) for k, v in names.items()},
                losses={f"{k}/{mode}": loss_terms(v, mode) for k, v in names.items() for mode in MODES})


@pytest.fixture(scope="module")
def reference():
    return json.loads(REFERENCE.read_text())


def test_configurations_are_unchanged(reference):
    current = resolved_configs()
    assert {name: current.get(name) for name in reference["configs"]} == reference["configs"]


@pytest.mark.parametrize("model", ["single", "joint"])
@pytest.mark.parametrize("mode", MODES)
def test_loss_terms_are_unchanged(reference, model, mode):
    expected, current = reference["losses"][f"{model}/{mode}"], loss_terms(model == "joint", mode)
    for name, value in expected.items():
        assert current[name] == pytest.approx(value, rel=1e-4, abs=1e-6), name


@pytest.mark.parametrize("model", ["single", "joint"])
def test_rollouts_are_unchanged(reference, model):
    current = rollout(model == "joint")
    expected = reference["rollouts"][model]
    for a, b in zip(current, expected) if model == "single" else [(current, expected)]:
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps(observe(), separators=(",", ":")) + "\n")
