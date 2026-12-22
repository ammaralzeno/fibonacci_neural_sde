"""Classical baselines: correlated geometric Brownian motion and the Vasicek model of the earlier experiments."""
import numpy as np

from experiments.neural_SDE.path_metrics import simulate_vasicek
from experiments.research.generators.base import Rollout


class CorrelatedGBM:
    """Daily log returns are N(m, C), with m and C from the training period or from each origin's history."""

    joint = True

    def __init__(self, calibration):
        if calibration not in ("train", "history"):
            raise ValueError(f"Unknown calibration {calibration!r}")
        self.conditional = calibration == "history"
        self.parameters = None

    @staticmethod
    def calibrate(prices):
        returns = np.diff(np.log(prices), axis=0)
        covariance = np.atleast_2d(np.cov(returns, rowvar=False))
        # The tiny ridge keeps the factorisation defined for an asset whose price did not move
        return returns.mean(0), np.linalg.cholesky(covariance + 1e-12 * np.eye(len(covariance)))

    def fit(self, train, validation, *, seed):
        self.parameters = self.calibrate(train)

    def sample(self, history, horizon, n_paths, *, seed):
        mean, factor = self.calibrate(history) if self.conditional else self.parameters
        shocks = np.random.default_rng(seed).standard_normal((n_paths, horizon, len(mean)))
        # mean is the average log return, so no -variance/2 term is needed
        growth = np.cumsum(mean + shocks @ factor.T, axis=1)
        growth = np.concatenate([np.zeros((n_paths, 1, len(mean))), growth], axis=1)
        return Rollout(history[-1] * np.exp(growth))


class Vasicek:
    """Mean reversion to the middle of the history's range, with the fixed parameters of Statistical_comparison."""

    conditional = True
    joint = False

    def fit(self, train, validation, *, seed):
        pass

    def sample(self, history, horizon, n_paths, *, seed):
        low, span = history.min(0), np.maximum(np.ptp(history, axis=0), 1e-8)
        start = np.broadcast_to((history[-1] - low) / span, (n_paths, history.shape[1]))
        paths = simulate_vasicek(start, horizon, np.random.default_rng(seed)).swapaxes(1, 2)
        return Rollout(paths * span + low)
