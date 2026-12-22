"""Figures and small tables of an experiment, made from the tables that evaluation.py returns.

The rows of a figure are named on its axis, so colour only separates generated from real data.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from amgm import config as amgm_config
from experiments.neural_SDE.gating_diagnostics.collection import write_manifest
from experiments.research.evaluation import MAX_LAG, REAL, compare

RESULTS = amgm_config.project_root / "Results"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
}
GENERATOR_LABELS = {
    "nsde_full": "Neural SDE, joint", "nsde_corr_only": "Neural SDE, correlation only",
    "nsde_context_only": "Neural SDE, context only", "nsde_independent": "Neural SDE, independent",
    "nsde_single": "Neural SDE, single asset", "gbm_train": "GBM, training period",
    "gbm_history": "GBM, last 252 days", "vasicek": "Vasicek", REAL: "Other real windows",
}
YEAR = 252
METRIC_LABELS = {  # label and the factor from daily values to the unit in the label
    "mean": ("Mean log return, % per year", 100 * YEAR), "std": ("Volatility, % per year", 100 * YEAR ** 0.5),
    "skewness": ("Skewness", 1), "excess_kurtosis": ("Excess kurtosis", 1),
    "wasserstein": ("Wasserstein-1, in real sd", 1), "acf_returns": ("ACF error, returns", 1),
    "acf_absolute": ("ACF error, absolute returns", 1), "acf_squared": ("ACF error, squared returns", 1),
    "invalid_share": ("Invalid paths, %", 100),
}


def _label(metric):
    return METRIC_LABELS.get(metric, (metric, 1))


def _in_units(table):
    factor = table.metric.map(lambda metric: _label(metric)[1])
    columns = [c for c in ("real", "value", "low", "high", "error") if c in table]
    return table.assign(**{c: table[c] * factor for c in columns})


def _generators(table):
    """Order of appearance, with the real windows last."""
    names = list(dict.fromkeys(table.generator))
    return [n for n in names if n != REAL] + [n for n in names if n == REAL]


def _names(generators):
    return [GENERATOR_LABELS.get(name, name) for name in generators]


def _rows(ax, generators):
    ax.set_yticks(range(len(generators)), _names(generators))
    ax.set_ylim(len(generators) - 0.5, -0.5)
    ax.grid(axis="x")


def _finished(fig):
    """Hand the figure to the caller only: it can be shown and saved, and is not kept open by pyplot."""
    plt.close(fig)
    return fig


def summary(table, column="error"):
    """One row per generator and one column per metric, averaged over assets, origins and seeds."""
    wide = _in_units(table).groupby(["generator", "metric"])[column].mean().unstack()
    metrics = [m for m in dict.fromkeys(table.metric) if wide[m].notna().any()]
    wide = wide.loc[_generators(table), metrics]
    return wide.set_axis(_names(wide.index), axis=0).set_axis([_label(m)[0] for m in metrics], axis=1)


def comparison(table, reference):
    """evaluation.compare in the units and with the names used in the figures."""
    result = compare(_in_units(table), reference)
    return result.assign(metric=[_label(m)[0] for m in result.metric], generator=_names(result.generator),
                         reference=_names(result.reference))


def plot_statistics(table, metrics=("mean", "std", "skewness", "excess_kurtosis")):
    """Each statistic per asset: median and middle 90% of the paths, with the real value as a dashed line."""
    names = _generators(table)
    values = _in_units(table).groupby(["asset", "metric", "generator"])[["real", "value", "low", "high"]].mean()
    assets = list(dict.fromkeys(table.asset))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(assets), len(metrics), sharey=True, sharex="col", squeeze=False,
                                 figsize=(2.6 * len(metrics) + 1.6, (0.27 * len(names) + 0.55) * len(assets) + 0.7),
                                 layout="constrained")
        for i, asset in enumerate(assets):
            for ax, metric in zip(axes[i], metrics):
                cell = values.loc[asset, metric].reindex(names)
                colors = [MUTED if name == REAL else BLUE for name in names]
                real = ax.axvline(cell.real.mean(), color=INK, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
                ax.hlines(range(len(names)), cell.low, cell.high, colors=colors, linewidth=2)
                dots = ax.scatter(cell.value, range(len(names)), s=48, c=colors, edgecolors="white", zorder=3)
                _rows(ax, names)
                if i == 0:
                    ax.set_title(_label(metric)[0])
            axes[i, 0].set_ylabel(asset, color=INK, fontweight="bold")
        fig.legend([real, dots], ["Real value in the test period", "Median and middle 90% of the paths"],
                   loc="outside upper left", ncols=2)
    return _finished(fig)


def plot_errors(table, metrics=("wasserstein", "acf_returns", "acf_absolute", "acf_squared")):
    """Error per metric: one small dot per asset and a large one for their mean."""
    names = _generators(table)
    errors = _in_units(table).groupby(["metric", "generator", "asset"]).error.mean()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(metrics), sharey=True, squeeze=False, layout="constrained",
                                 figsize=(2.6 * len(metrics) + 1.6, 0.32 * len(names) + 1.3))
        handles, labels = [], ["Mean of the assets", "One asset"]
        for ax, metric in zip(axes[0], metrics):
            for row, name in enumerate(names):
                color, values = MUTED if name == REAL else BLUE, errors[metric, name]
                dots = (ax.scatter(values.mean(), row, s=64, c=color, edgecolors="white", zorder=3),
                        ax.scatter(values, [row] * len(values), s=16, c=color, alpha=0.4, linewidths=0))
                handles = handles or list(dots)
            if REAL in names:
                line = ax.axvline(errors[metric, REAL].mean(), color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)),
                                  zorder=1)
            _rows(ax, names)
            ax.set_xlim(left=0)
            ax.locator_params(axis="x", nbins=4)
            ax.set_title(_label(metric)[0])
        if REAL in names:
            handles, labels = handles + [line], labels + ["Error of other real windows"]
        fig.legend(handles, labels, loc="outside upper left", ncols=3)
    return _finished(fig)


def plot_autocorrelations(curves):
    """Autocorrelation by lag, averaged over assets, origins and seeds: one row per generator.

    The other real windows are left out: averaged over origins they contain the same test years as the real line.
    """
    curves = curves[curves.generator != REAL]
    names, series = _generators(curves), list(dict.fromkeys(curves.series))
    values = curves.groupby(["generator", "series", "lag"])[["real", "value"]].mean()
    titles = {"returns": "Returns", "absolute": "Absolute returns", "squared": "Squared returns"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(names), len(series), sharex=True, sharey=True, squeeze=False,
                                 layout="constrained", figsize=(2.8 * len(series) + 1, 1.25 * len(names) + 0.8))
        for i, name in enumerate(names):
            for ax, kind in zip(axes[i], series):
                cell = values.loc[name, kind]
                ax.axhline(0, color=MUTED, linewidth=0.8)
                real, = ax.plot(cell.index, cell.real, color=INK, linewidth=2)
                generated, = ax.plot(cell.index, cell.value, color=BLUE, linewidth=2)
                ax.grid(axis="y")
                ax.set_xticks([1, 5, 10, 15, MAX_LAG])
                if i == 0:
                    ax.set_title(titles.get(kind, kind))
            axes[i, 0].set_ylabel(GENERATOR_LABELS.get(name, name).replace(", ", ",\n"), color=INK)
        for ax in axes[-1]:
            ax.set_xlabel("Lag in days")
        fig.legend([real, generated], ["Real test period", "Mean of the generated paths"], loc="outside upper left",
                   ncols=2)
    return _finished(fig)


def export(run, figures=None, tables=None, folder=None):
    """Write figures (PNG) and small tables (CSV) to Results/<experiment>/, with a note of the run they came from."""
    folder = RESULTS / run.cfg.name if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, figure in (figures or {}).items():
        figure.savefig(folder / f"{name}.png")
    for name, table in (tables or {}).items():
        table.to_csv(folder / f"{name}.csv", float_format="%.4g")
    manifest = json.loads((run.folder / "manifest.json").read_text())
    write_manifest(folder / "source.json", dict(
        run=f"{run.cfg.name}/{run.cfg.key}", config=run.cfg.to_dict(),
        **{k: manifest[k] for k in ("created", "commit", "uncommitted_changes", "prices_sha256", "origins")}))
    return folder
