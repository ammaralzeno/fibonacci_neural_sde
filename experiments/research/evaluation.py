"""Compare generated prices with real prices, one asset at a time.

Every metric is computed per path and then summarised, because pooling the returns of all paths would hide
differences between them. The same metrics are computed for other real windows of the asset (the generator
"real"): a model is good when its error is close to theirs, not when it is zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.neural_SDE.end_to_end.measurements import holm, interval, sign_permutation
from experiments.neural_SDE.path_metrics import (
    autocorrelation, excess_kurtosis, log_returns, rmse, skewness, wasserstein,
)
from experiments.research.data import other_windows

REAL = "real"
MAX_LAG = 20


def _summary(values):
    low, median, high = np.quantile(values, [0.05, 0.5, 0.95])
    return {"value": median, "low": low, "high": high}


def statistic(function):
    """A property of one window, such as its volatility. The error is the difference to the real window."""
    def measure(returns, real):
        result, target = _summary(function(returns)), float(function(real))
        return result | {"real": target, "error": abs(result["value"] - target)}
    return measure


def distance(function):
    """A distance between one path and the real window, which is itself the error."""
    def measure(returns, real):
        result = _summary(function(returns, real))
        return result | {"error": result["value"]}
    return measure


def acf_error(transform):
    """RMSE over lags 1-20 between the autocorrelation averaged over paths and that of the real window."""
    def measure(returns, real):
        error = float(rmse(autocorrelation(transform(returns), MAX_LAG).mean(0),
                           autocorrelation(transform(real), MAX_LAG)))
        return {"value": error, "error": error}
    return measure


# What the autocorrelation is computed on: returns, and two measures of volatility clustering
ACF_SERIES = {"returns": lambda r: r, "absolute": np.abs, "squared": np.square}

# To add a metric, add a function (returns of shape (paths, T), real returns of shape (T,)) -> value, error, ...
METRICS = {
    "mean": statistic(lambda r: r.mean(-1)),
    "std": statistic(lambda r: r.std(-1)),
    "skewness": statistic(skewness),
    "excess_kurtosis": statistic(excess_kurtosis),
    "wasserstein": distance(lambda r, real: wasserstein(r, real) / real.std()),  # in real standard deviations
    **{f"acf_{name}": acf_error(transform) for name, transform in ACF_SERIES.items()},
}


def _windows(run):
    """Yield (labels, returns of the valid paths, real returns, share of invalid paths) for every comparison."""
    for origin in run.origins:
        sources = [(REAL, 0, other_windows(run.panel, origin))]
        sources += [(name, seed, None) for name in run.cfg.generators for seed in run.cfg.seeds]
        for name, seed, prices in sources:
            prices = run.load(name, seed, origin).prices if prices is None else prices
            for i, asset in enumerate(run.panel.assets):
                paths = prices[..., i].astype(np.float64)
                valid = (np.isfinite(paths) & (paths > 0)).all(axis=1)
                labels = dict(generator=name, seed=seed, origin=origin.date, asset=asset)
                yield labels, log_returns(paths[valid]), log_returns(origin.future[:, i]), 1 - valid.mean()


def evaluate(run, metrics=tuple(METRICS)):
    """Long table with one row per generator, seed, origin, asset and metric.

    value is the median over the paths and low to high the range of the middle 90%; error is smaller for paths that
    are closer to the real window. invalid_share counts the paths with a price that is not positive, which the
    other metrics have to leave out.
    """
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics {sorted(unknown)}; choose from {sorted(METRICS)}")
    rows = []
    for labels, returns, real, invalid in _windows(run):
        labels["paths"] = len(returns)
        rows.append(labels | {"metric": "invalid_share", "value": invalid, "error": invalid})
        rows += [labels | {"metric": m} | (METRICS[m](returns, real) if len(returns) else {}) for m in metrics]
    return pd.DataFrame(rows).reindex(columns=["generator", "seed", "origin", "asset", "metric", "real", "value",
                                               "low", "high", "error", "paths"])


def autocorrelations(run):
    """Long table with the autocorrelation at each lag: of the real window, and averaged over the paths."""
    parts = []
    for labels, returns, real, _ in _windows(run):
        for series, transform in ACF_SERIES.items():
            if len(returns):
                parts.append(pd.DataFrame(labels | {
                    "series": series, "lag": np.arange(1, MAX_LAG + 1),
                    "real": autocorrelation(transform(real), MAX_LAG),
                    "value": autocorrelation(transform(returns), MAX_LAG).mean(0)}))
    return pd.concat(parts, ignore_index=True)


def compare(table, reference, samples=10000):
    """Paired difference in error to a reference generator, per metric; negative means closer to the real data.

    The asset is the independent unit, so the differences are first averaged over seeds and origins. With n assets
    the smallest possible p-value is about 2 / 2**n. p_holm corrects for all rows of the table.
    """
    errors = table[(table.generator != REAL) & (table.metric != "invalid_share")].pivot(
        index=["metric", "asset", "seed", "origin"], columns="generator", values="error")
    if reference not in errors:
        raise ValueError(f"No results for the reference {reference!r}")
    differences = errors.sub(errors[reference], axis=0).drop(columns=reference).groupby(["metric", "asset"]).mean()
    rows, rng = [], np.random.default_rng(0)
    for metric, group in differences.groupby("metric"):
        for name in group:
            values = group[name].dropna().to_numpy()
            if not len(values):  # not a single valid path; see invalid_share
                continue
            low, high = interval(values, rng, samples)
            rows.append(dict(metric=metric, generator=name, reference=reference, difference=values.mean(), low=low,
                             high=high, assets=len(values), p=sign_permutation(values, rng, samples)))
    result = pd.DataFrame(rows)
    return result.assign(p_holm=holm(result.p)) if len(result) else result
