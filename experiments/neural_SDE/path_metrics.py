"""Path-level metrics comparing real and synthetic price paths.

Marginal and Fibonacci-interaction metrics follow Statistical_comparison.ipynb (white paper Sec. 3.2);
the cross-asset metrics extend them to (paths, time, assets) arrays.
"""

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, kurtosis, skew

from amgm.fibonacci import EVENT_TO_EXPERT, FIB_RATIOS
from experiments.neural_SDE.fibonacci_state_detection import EventType, detect_fibonacci_interactions

VASICEK_KAPPA, VASICEK_MU, VASICEK_SIGMA, VASICEK_DT = 0.015, 0.50, 0.015, 1.0
EVENTS = {expert: EventType(event) for event, expert in EVENT_TO_EXPERT.items()}
FIB_LEVELS = np.asarray(FIB_RATIOS)  # levels of a path normalized by its history min and range


def simple_returns(prices):
    """Simple daily returns P_t / P_{t-1} - 1 along the last axis."""
    return prices[..., 1:] / prices[..., :-1] - 1.0


def log_returns(prices):
    """Daily log returns log(P_t / P_{t-1}) along the last axis."""
    return np.diff(np.log(prices), axis=-1)


def skewness(x):
    """Sample skewness along the last axis; 0 for a normal distribution."""
    return skew(x, axis=-1)


def excess_kurtosis(x):
    """Sample kurtosis minus 3 along the last axis; 0 for a normal distribution."""
    return kurtosis(x, axis=-1)


def wasserstein(x, reference):
    """Wasserstein-1 distance along the last axis between equally long samples, in the units of the data."""
    if x.shape[-1] != reference.shape[-1]:
        raise ValueError(f"Samples need the same length, got {x.shape[-1]} and {reference.shape[-1]}")
    return np.abs(np.sort(x, axis=-1) - np.sort(reference, axis=-1)).mean(axis=-1)


def max_drawdown(prices):
    """Largest peak-to-trough loss as a positive fraction along the last axis."""
    peak = np.maximum.accumulate(prices, axis=-1)
    return ((peak - prices) / peak).max(axis=-1)


def autocorrelation(x, max_lag=20):
    """Autocorrelation at lags 1 to max_lag along the last axis; returns shape (..., max_lag)."""
    x = x - x.mean(axis=-1, keepdims=True)
    variance = np.maximum((x**2).sum(axis=-1), 1e-12)
    return np.stack([(x[..., lag:] * x[..., :-lag]).sum(axis=-1) / variance for lag in range(1, max_lag + 1)], axis=-1)


def lag1_autocorr(x):
    """Lag-1 autocorrelation along the last axis."""
    return autocorrelation(x, 1)[..., 0]


def rmse(a, b):
    """Root mean squared difference along the last axis."""
    return np.sqrt(((a - b) ** 2).mean(axis=-1))


def simulate_vasicek(x0, n_steps, rng):
    """Vasicek paths (exact discretization, fixed parameters) of shape x0.shape + (n_steps + 1,)."""
    phi = np.exp(-VASICEK_KAPPA * VASICEK_DT)
    step_std = VASICEK_SIGMA * np.sqrt((1.0 - phi**2) / (2.0 * VASICEK_KAPPA))
    path = [np.asarray(x0, dtype=np.float64)]
    for _ in range(n_steps):
        path.append(VASICEK_MU + (path[-1] - VASICEK_MU) * phi + step_std * rng.standard_normal(path[-1].shape))
    return np.stack(path, axis=-1)


def fib_distance(normalized):
    """Distance of each step to the nearest fixed Fibonacci level; paths are normalized by their history."""
    return np.abs(normalized[..., None] - FIB_LEVELS).min(axis=-1)


def fib_event_counts(normalized_path):
    """Event counts of the Fibonacci interaction state machine, shape (3 events, 7 levels)."""
    counts = np.zeros((len(EVENTS), len(FIB_LEVELS)))
    for event in detect_fibonacci_interactions(normalized_path, FIB_LEVELS):
        for row, event_type in enumerate(EVENTS.values()):
            if event["event_type"] is event_type:
                counts[row, np.argmin(np.abs(FIB_LEVELS - event["fib_level"]))] += 1
    return counts


def js_distance(counts_a, counts_b):
    """Base-2 Jensen-Shannon distance between two level-count histograms."""
    if counts_a.sum() == 0 or counts_b.sum() == 0:
        return np.nan
    return float(jensenshannon(counts_a / counts_a.sum(), counts_b / counts_b.sum(), base=2.0))


def ks_distance(a, b):
    """Two-sample Kolmogorov-Smirnov statistic."""
    return float(ks_2samp(np.ravel(a), np.ravel(b)).statistic)


def correlation_error(real_returns, returns):
    """Off-diagonal MAE and Frobenius error of the pooled correlation matrix versus real; (paths, T, N) inputs."""
    n = returns.shape[-1]
    real_corr = np.corrcoef(real_returns.reshape(-1, n), rowvar=False)
    diff = np.corrcoef(returns.reshape(-1, n), rowvar=False) - real_corr
    return float(np.abs(diff[~np.eye(n, dtype=bool)]).mean()), float(np.linalg.norm(diff))


def cross_correlation(returns, lags=range(-5, 6)):
    """corr(r_i[t], r_j[t + lag]) pooled over paths for every pair i < j; shape (pairs, lags)."""
    n, steps = returns.shape[-1], returns.shape[1]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            out.append([
                np.corrcoef(returns[:, max(-lag, 0) : steps - max(lag, 0), i].ravel(),
                            returns[:, max(lag, 0) : steps - max(-lag, 0), j].ravel())[0, 1]
                for lag in lags
            ])
    return np.asarray(out)


def tail_dependence(returns, q=0.05):
    """Mean over ordered pairs of P(r_j in tail | r_i in tail) for the lower and the upper q-tail."""
    r = returns.reshape(-1, returns.shape[-1])
    lower, upper = r <= np.quantile(r, q, axis=0), r >= np.quantile(r, 1.0 - q, axis=0)
    n = r.shape[1]
    return tuple(
        float(np.mean([(t[:, i] & t[:, j]).sum() / t[:, i].sum() for i in range(n) for j in range(n) if i != j]))
        for t in (lower, upper)
    )


def conditional_stats(returns, distance, eps=0.02):
    """Moments of r_j and corr(r_i, r_j) on days with asset i within eps of a Fibonacci level, averaged over
    ordered pairs; the unconditional values (all days) are returned alongside. distance is aligned with returns."""
    n = returns.shape[-1]
    cond, uncond = [], []
    for i in range(n):
        near = distance[..., i] < eps
        for j in range(n):
            if i == j:
                continue
            for mask, rows in ((near, cond), (np.ones_like(near), uncond)):
                ri, rj = returns[..., i][mask], returns[..., j][mask]
                rows.append([mask.sum(), rj.mean(), rj.std(), np.corrcoef(ri, rj)[0, 1] if mask.sum() > 2 else np.nan])
    return {f"{k}_{name}": float(v) for k, rows in (("cond", cond), ("uncond", uncond))
            for name, v in zip(("n", "mean", "std", "corr"), np.nanmean(rows, axis=0))}
