"""Exercise the current reward API and distinguish utilization from specialization."""
import math

import pytest
import torch

from amgm.models.neural_SDE.gate_regularizers import (
    GATE_REGULARIZERS, adaptive_entropy_reward, balance_loss, categorical_entropy, gate_loss_terms, gate_reward,
)
from amgm.models.neural_SDE.runner import EntropyBetaScheduler, TemperatureScheduler

# Reward of a collapsed, a uniform and a balanced one-hot gate with two experts. Every regularizer needs an entry.
EXPECTED = {
    "entropy": [0, math.log(2), 0],
    "adaptive_entropy": [0, math.log(2), 0],
    "regional_variance": [0, 0, .25],
    "mutual_info": [0, 0, math.log(2)],
}


@pytest.mark.parametrize("mode", GATE_REGULARIZERS)
def test_uniform_mixing_and_balanced_specialization_are_different(mode):
    collapsed = torch.tensor([[1., 0.]] * 10)
    uniform = torch.full((10, 2), .5)
    specialized = torch.tensor([[1., 0.]] * 5 + [[0., 1.]] * 5)
    for probabilities, value in zip([collapsed, uniform, specialized], EXPECTED[mode]):
        assert gate_reward(mode, probabilities, 1.).item() == pytest.approx(value, abs=1e-6)
    assert balance_loss(collapsed).item() == .5
    assert balance_loss(uniform).item() == balance_loss(specialized).item() == 0


@pytest.mark.parametrize("mode", GATE_REGULARIZERS)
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


def test_adaptive_entropy_boosts_rare_experts_up_to_the_clip():
    pi = torch.tensor([[.98, .01, .01]] * 4)  # rare experts have 3% of their fair share
    entropy = -(pi[0] * pi[0].log())
    for clip, boost in [(.1, 10), (.5, 2)]:
        expected = entropy[0] + boost * entropy[1:].sum()
        assert adaptive_entropy_reward(pi, 1., clip).item() == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize("mode", GATE_REGULARIZERS)
def test_loss_terms_combine_reward_balance_and_statistics(mode):
    pi = torch.tensor([[.7, .2, .1], [.1, .6, .3]])
    terms = gate_loss_terms(mode, pi, .5, 2., adaptive_entropy_clip=.1)
    assert torch.equal(terms["gate_reg_term"], gate_reward(mode, pi, .5))
    assert torch.equal(terms["balance_term"], 2 * balance_loss(pi))
    assert torch.equal(terms["entropy_term"], .5 * categorical_entropy(pi).mean())
    torch.testing.assert_close(terms["pi_mean"], torch.tensor([.4, .4, .2]))
    torch.testing.assert_close(terms["mean_pi_var"], torch.tensor((.09 + .04 + .01) / 3))


@pytest.mark.parametrize("scheduler", [EntropyBetaScheduler, TemperatureScheduler])
def test_schedulers_warm_up_decay_and_resume(scheduler):
    schedule = scheduler(5., 1., 2, 4)
    values = [schedule.step() for _ in range(8)]
    assert values[:3] == [5., 5., 5.] and values[-2:] == [1., 1.]
    assert values[4] == pytest.approx(3.)  # halfway through the cosine
    assert values == sorted(values, reverse=True)
    resumed = scheduler(5., 1., 2, 4)
    resumed.load_state_dict({"current_step": 4})
    assert resumed.step() == values[4]
