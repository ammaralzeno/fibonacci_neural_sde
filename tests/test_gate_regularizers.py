"""Exercise the current reward API and distinguish utilization from specialization."""
import math

import pytest
import torch

from amgm.models.neural_SDE.gate_regularizers import gate_reward, balance_loss


@pytest.mark.parametrize("mode,expected", [
    ("entropy", [0, math.log(2), 0]),
    ("adaptive_entropy", [0, math.log(2), 0]),
    ("regional_variance", [0, 0, .25]),
    ("mutual_info", [0, 0, math.log(2)]),
])
def test_uniform_mixing_and_balanced_specialization_are_different(mode, expected):
    collapsed = torch.tensor([[1., 0.]] * 10)
    uniform = torch.full((10, 2), .5)
    specialized = torch.tensor([[1., 0.]] * 5 + [[0., 1.]] * 5)
    for probabilities, value in zip([collapsed, uniform, specialized], expected):
        assert gate_reward(mode, probabilities, 1.).item() == pytest.approx(value, abs=1e-6)
    assert balance_loss(collapsed).item() == .5
    assert balance_loss(uniform).item() == balance_loss(specialized).item() == 0


@pytest.mark.parametrize("mode", ["entropy", "adaptive_entropy", "regional_variance", "mutual_info"])
def test_rewards_have_finite_gradients_and_respect_strength(mode):
    logits = torch.tensor([[1., -2., .1], [-1., 2., .3]], requires_grad=True)
    pi = logits.softmax(-1)
    reward = gate_reward(mode, pi, .7)
    assert torch.isclose(reward, 7 * gate_reward(mode, pi, .1))
    reward.backward()
    assert torch.isfinite(logits.grad).all()


def test_unknown_regularizer_rejected():
    with pytest.raises(ValueError, match="Unknown gate_reg_mode"):
        gate_reward("missing", torch.full((2, 3), 1/3), .1)
