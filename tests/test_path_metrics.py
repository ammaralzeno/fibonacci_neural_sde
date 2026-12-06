import numpy as np

from experiments.neural_SDE.path_metrics import (
    conditional_stats, correlation_error, cross_correlation, fib_distance, fib_event_counts, js_distance,
    lag1_autocorr, max_drawdown, simple_returns, simulate_vasicek, tail_dependence,
)


def test_returns_and_drawdown():
    prices = np.array([100.0, 120.0, 60.0, 90.0])
    np.testing.assert_allclose(simple_returns(prices), [0.2, -0.5, 0.5])
    assert max_drawdown(prices) == 0.5


def test_lag1_autocorr_alternating():
    assert lag1_autocorr(np.array([1.0, -1.0] * 50)) < -0.95


def test_js_distance():
    counts = np.array([3.0, 1.0, 0.0])
    assert js_distance(counts, counts) == 0.0
    assert js_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 1.0
    assert np.isnan(js_distance(counts, np.zeros(3)))


def test_fib_distance_and_events():
    np.testing.assert_allclose(fib_distance(np.array([0.5, 0.55])), [0.0, 0.05])
    path = np.concatenate([np.linspace(0.8, 0.5, 10), np.full(5, 0.5), np.linspace(0.5, 0.2, 15)])
    counts = fib_event_counts(path)
    assert counts.shape == (3, 7) and counts[2].sum() >= 1


def test_vasicek_shape_and_start():
    path = simulate_vasicek(np.full((5, 3), 0.7), 20, np.random.default_rng(0))
    assert path.shape == (5, 3, 21) and np.all(path[..., 0] == 0.7)


def test_dependence_metrics():
    rng = np.random.default_rng(0)
    common = rng.standard_normal((200, 100, 1))
    same = np.concatenate([common, common], axis=-1)
    indep = rng.standard_normal((200, 100, 2))
    assert tail_dependence(same)[0] == 1.0
    assert abs(tail_dependence(indep)[0] - 0.05) < 0.02
    mae, fro = correlation_error(same, same)
    assert mae == 0.0 and fro == 0.0
    assert correlation_error(same, indep)[0] > 0.9
    assert cross_correlation(same)[0, 5] > 0.99 and cross_correlation(same).shape == (1, 11)


def test_conditional_filter():
    rng = np.random.default_rng(1)
    returns = rng.standard_normal((50, 40, 2))
    distance = np.where(rng.random((50, 40, 2)) < 0.3, 0.0, 1.0)
    stats = conditional_stats(returns, distance)
    assert 0.2 < stats["cond_n"] / stats["uncond_n"] < 0.4
    assert stats["uncond_n"] == 50 * 40
