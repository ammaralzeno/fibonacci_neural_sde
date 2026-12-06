import pytest
import torch

from amgm.models.mlp_multi import NeuralSDEMoEMultiAsset
from experiments.neural_SDE.trainer_cfg.neural_SDE.US_Stocks_Multi import GATE_VARIANTS, apply_gate_variant, get_trainer_cfg

W, N = 252, 3


def forward(**kwargs):
    model = NeuralSDEMoEMultiAsset(W, N, hidden_sizes=(32, 16), **kwargs)
    return model, model(torch.rand(8, W, N), torch.randn(8, N, 7))


@pytest.mark.parametrize("gate_inputs", ["h", "features", "h+features"])
def test_gate_input_modes(gate_inputs):
    _, (mu, chol_sigma, pi) = forward(gate_inputs=gate_inputs)
    assert mu.shape == (8, N) and chol_sigma.shape == (8, N, N) and pi.shape == (8, N, 3)
    torch.testing.assert_close(pi.sum(-1), torch.ones(8, N))


def test_unknown_gate_inputs():
    with pytest.raises(ValueError):
        forward(gate_inputs="unknown")


def test_frozen_correlation_is_identity():
    model, _ = forward(learn_corr=False)
    torch.testing.assert_close(model.correlation_matrix(), torch.eye(N))


def test_default_config_is_paper_baseline():
    cfg = get_trainer_cfg()
    assert cfg["gate_reg_mode"] == "entropy" and cfg["gate_temperature_decay_steps"] == 0
    assert cfg["model_cfg"]["gate_inputs"] == "h"
    assert apply_gate_variant(get_trainer_cfg(), "baseline") == cfg


def test_gate_variant_overrides():
    cfg = apply_gate_variant(get_trainer_cfg(), "regional_variance_features")
    assert cfg["gate_reg_mode"] == "regional_variance" and cfg["model_cfg"]["gate_inputs"] == "features"
    assert set(GATE_VARIANTS) == {"baseline", "regional_variance", "regional_variance_features"}
