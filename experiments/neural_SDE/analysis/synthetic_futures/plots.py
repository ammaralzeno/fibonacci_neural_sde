"""Figures for the synthetic-future / gate analysis. Every function returns the figure and saves a PNG."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from experiments.neural_SDE.gating_diagnostics.statistics import RATIOS
from .config import (EXPERT_COLORS, EXPERTS, LABELS, PATH_COLORS, PROBS, SET_LABELS, TEST_SETS, VARIANT_COLORS,
                     VARIANTS)
from .metrics import QUANTILES, detect_events, scale
from .rollouts import load as load_npz

TEXT, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
FAN = {"outer": "#cce3fd", "inner": "#9dc8f7", "mean": "#0e3d7e"}   # one-hue blue ramp of the reference palette
GENERATORS = (*VARIANTS, "vasicek", "gbm")
LINESTYLES = {"vasicek": "--", "gbm": ":"}
FIB_NAMES = [f"{r:.3f}" for r in RATIOS]


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8c8c8c",
        "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": .6, "grid.alpha": .8, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2, "axes.titlelocation": "left"})


def save(fig, s, name):
    path = Path(s["output_dir"]) / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


def _generator_line(name):
    return dict(color=VARIANT_COLORS[name], linestyle=LINESTYLES.get(name, "-"), label=LABELS[name])


def _valid_paths(payload, history):
    """History-scaled numerically valid synthetic paths and the validity mask."""
    prices = np.asarray(payload["prices"], float)
    valid = np.isfinite(prices).all(1) & (prices > 0).all(1)
    return scale(prices[valid], history), valid


def _diverged(ax):
    ax.text(.5, .5, "every synthetic path diverged\n(non-finite or non-positive)", transform=ax.transAxes,
            ha="center", va="center", color=MUTED)


# ------------------------------------------------------------------ 1. data provenance

def plot_data_overview(prep, sets, s):
    """Which prices trained the generator, which futures test it, and what the market did meanwhile."""
    cfg, m = prep.cfg, prep.membership
    fig, (gantt, market) = plt.subplots(2, 1, figsize=(13, 7.2), height_ratios=[1.15, 1], sharex=True)
    rows = [("Generator price history", pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["validation_end"]), "#4d4d4d",
             f"{len(prep.cohorts['generator'])} stocks, adjusted close"),
            ("Training + validation windows (end dates)", m.window_end.min(), m.window_end.max(), "#8c8c8c",
             f"{(m.split == 'train').sum():,} train / {(m.split == 'validation').sum():,} val windows, random split")]
    for name in TEST_SETS:
        cohort = sets[name]
        first = min(pd.Timestamp(o["origin_date"]) for o in cohort)
        last = max(pd.Timestamp(o["dates"][-1]) for o in cohort)
        stocks = len({o["issue_id"] for o in cohort})
        rows.append((f"Test futures: {SET_LABELS[name]}", first, last, PATH_COLORS["original"],
                     f"{stocks} stocks, {len(cohort)} origins x {s['horizon']} days"))
    for y, (label, start, end, color, note) in enumerate(rows[::-1]):
        gantt.barh(y, (end - start).days, left=start, height=.55, color=color, alpha=.85)
        gantt.text(start, y + .38, label, fontsize=9, fontweight="bold", va="bottom")
        gantt.text(end + pd.Timedelta(days=12), y, note, fontsize=8.5, va="center", color=MUTED)
    gantt.set_yticks([])
    gantt.set_ylim(-.6, len(rows) - .1)
    gantt.grid(axis="y", visible=False)
    gantt.axvline(pd.Timestamp(cfg["validation_end"]), color=TEXT, linewidth=1, linestyle="--")
    gantt.set_title("What the models were trained on and what they are tested on")
    for ids, label, ls in [(prep.cohorts["generator"], "Generator (training) stocks", "-"),
                           ({o["issue_id"] for o in sets["unseen_stocks"]}, "Unseen test stocks", "--")]:
        f = prep.frame[prep.frame.IssueId.isin(ids)].pivot(index="Date", columns="IssueId", values="ClAdjLoc")
        index = (1 + f.pct_change(fill_method=None).mean(1).fillna(0)).cumprod()  # equal-weight daily rebalanced
        market.plot(index.index, index.to_numpy(), color=TEXT if ls == "-" else MUTED, linestyle=ls,
                    linewidth=1.6, label=label)
    market.axvspan(pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["validation_end"]), color="#efefef", zorder=0)
    market.axvline(pd.Timestamp(cfg["validation_end"]), color=TEXT, linewidth=1, linestyle="--")
    market.text(pd.Timestamp(cfg["start"]) + pd.Timedelta(days=20), .97, "training period", transform=market.get_xaxis_transform(),
                va="top", color=MUTED)
    market.text(pd.Timestamp(cfg["validation_end"]) + pd.Timedelta(days=20), .97, "test period (never trained on)",
                transform=market.get_xaxis_transform(), va="top", color=MUTED)
    market.set_ylabel("Equal-weight index (start = 1)")
    market.set_title("Market context: 2018 Q4 sell-off, calm 2019, 2020 crash")
    market.legend(loc="upper left", bbox_to_anchor=(0, .9))
    fig.tight_layout()
    return save(fig, s, "01_data_overview")


def plot_stock_examples(prep, sets, s, issue_ids):
    fig, axes = plt.subplots(len(issue_ids), 1, figsize=(13, 2.1 * len(issue_ids)), sharex=True, squeeze=False)
    cfg = prep.cfg
    for ax, iid in zip(axes[:, 0], issue_ids):
        g = prep.frame[prep.frame.IssueId == iid]
        ax.plot(g.Date, g.ClAdjLoc, color=TEXT, linewidth=1.2)
        ax.axvspan(pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["validation_end"]), color="#efefef", zorder=0)
        for name, marker in [("in_sample", "|"), ("out_of_time", "|"), ("unseen_stocks", "|")]:
            for o in sets[name]:
                if o["issue_id"] == iid:
                    d = pd.Timestamp(o["origin_date"])
                    ax.axvline(d, color=PATH_COLORS["original"], linewidth=.9, alpha=.8)
        seen = "training stock" if iid in prep.cohorts["generator"] else "unseen stock"
        ax.set_title(f"{iid} ({seen}); green lines = test origins (each followed by a 100-day future)", fontsize=9.5)
        ax.set_ylabel("ClAdjLoc")
    fig.tight_layout()
    return save(fig, s, "02_stock_examples")


# ------------------------------------------------------------------ 2. training

def _seed_band(ax, frame, x, y, color, label, linestyle="-"):
    stats = frame.groupby(x)[y].agg(["mean", "min", "max"])
    ax.fill_between(stats.index, stats["min"], stats["max"], color=color, alpha=.15, linewidth=0)
    ax.plot(stats.index, stats["mean"], color=color, label=label, linestyle=linestyle)


def plot_training_curves(logs, runs, s):
    loss = logs["loss"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    panels = [("val/loss_sde", "Validation NLL (loss_sde)"), ("train/loss_sde_epoch", "Training NLL (loss_sde)"),
              ("gate_temperature", "Gate temperature T"), ("train/entropy_beta", "Regulariser weight beta")]
    for ax, (column, title) in zip(axes, panels):
        for variant in VARIANTS:
            frame = loss[loss.variant.eq(variant)].dropna(subset=[column])
            if not frame.empty:
                _seed_band(ax, frame, "epoch", column, VARIANT_COLORS[variant], LABELS[variant])
        ax.set_title(title)
        ax.set_xlabel("epoch")
    for row in runs.itertuples():
        axes[0].scatter(row.best_epoch, row.best_val_loss_sde, color=VARIANT_COLORS[row.variant], s=40,
                        edgecolor="white", zorder=5)
    axes[0].legend(title="mean and seed range; dots = selected epoch", title_fontsize=8)
    fig.tight_layout()
    return save(fig, s, "03_training_curves")


def plot_gate_training(logs, s, seed=None):
    """Per-batch gate means (one seed), validation winner shares and sharpness per epoch (all seeds)."""
    seed = seed or int(logs["batch"].seed.min())
    fig, axes = plt.subplots(len(VARIANTS), 3, figsize=(15, 3.6 * len(VARIANTS)), squeeze=False)
    for r, variant in enumerate(VARIANTS):
        batch = logs["batch"][(logs["batch"].variant == variant) & (logs["batch"].seed == seed)]
        epoch = logs["epoch"][(logs["epoch"].variant == variant) & (logs["epoch"].split == "validation")]
        ax = axes[r, 0]
        for expert, p in zip(EXPERTS, PROBS):
            ax.plot(batch.step, batch[p].rolling(10, min_periods=1).mean(), color=EXPERT_COLORS[expert], label=expert)
        ax.set_ylim(0, 1)
        ax.set_title(f"{LABELS[variant]}\nmean gate weight per training batch (seed {seed})")
        ax.set_xlabel("optimizer step")
        ax = axes[r, 1]
        for expert, p in zip(EXPERTS, PROBS):
            _seed_band(ax, epoch, "epoch", p + "_winner_share", EXPERT_COLORS[expert], expert)
        ax.set_ylim(0, 1)
        ax.set_title(f"{LABELS[variant]}\nvalidation: share of windows each expert wins")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax = axes[r, 2]
        _seed_band(ax, epoch, "epoch", "entropy", TEXT, "normalised entropy (1 = uniform)")
        _seed_band(ax, epoch, "epoch", "confidence", MUTED, "confidence (mean max weight)", "--")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{LABELS[variant]}\nvalidation: how sharp the gate is")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].legend(loc="upper right", ncol=3)
    axes[0, 2].legend(loc="lower left")
    fig.tight_layout()
    return save(fig, s, "04_gate_during_training")


def plot_epoch_alignment(ea, s):
    """Does training teach the gate to weight the expert that matches the real event? (real test futures)"""
    sets = [n for n in TEST_SETS if n in set(ea.set)]
    fig, axes = plt.subplots(len(VARIANTS) + 1, len(sets), figsize=(6.5 * len(sets), 3.2 * (len(VARIANTS) + 1)),
                             squeeze=False, sharex=True)
    for c, name in enumerate(sets):
        frame = ea[ea.set.eq(name)].copy()
        for r, variant in enumerate(VARIANTS):
            ax = axes[r, c]
            sub = frame[frame.variant.eq(variant)].copy()
            for expert in EXPERTS:
                sub["lift"] = sub[f"p_correct_{expert}"] - sub[f"base_{expert}"]
                _seed_band(ax, sub, "epoch", "lift", EXPERT_COLORS[expert], f"{expert} events")
            ax.axhline(0, color=TEXT, linewidth=.8)
            ax.set_title(f"{LABELS[variant]}, {SET_LABELS[name]}")
            ax.set_ylabel("weight on matching expert\nminus its average weight")
        ax = axes[-1, c]
        for variant in VARIANTS:
            _seed_band(ax, frame[frame.variant.eq(variant)], "epoch", "balanced_accuracy", VARIANT_COLORS[variant],
                       LABELS[variant])
        ax.axhline(1 / 3, color=TEXT, linewidth=.8, linestyle="--")
        ax.text(ax.get_xlim()[0], 1 / 3, " chance", va="bottom", color=MUTED, fontsize=8)
        ax.set_title("Winner expert = event type (balanced accuracy)")
        ax.set_xlabel("epoch")
    axes[0, 0].legend(loc="best")
    axes[-1, 0].legend(loc="best")
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    return save(fig, s, "05_gate_alignment_by_epoch")


# ------------------------------------------------------------------ 3. rollouts with gates

def _date_tick(ax, x0, date):
    ticks = [t for t in ax.get_xticks() if abs(t - x0) > 12 and ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(sorted(ticks + [x0]))
    labels = [str(date) if t == x0 else f"{int(t)}" for t in ax.get_xticks()]
    ax.set_xticklabels(labels)
    for tick, label in zip(ax.get_xticks(), ax.get_xticklabels()):
        if tick == x0:
            label.set_rotation(30)
            label.set_horizontalalignment("right")
            label.set_fontweight("bold")


def plot_rollout_with_gates(payloads, origin, references, s, name=None):
    """Original future vs the synthetic-future distribution, with the gate that produced it.

    Row 1  the Statistical_comparison view: full history, fixed Fibonacci levels from that history.
    Row 2  zoom on the future: 5-95% / 25-75% fan, MC mean and median, one sampled path, random synthetic,
           original future, and the Fibonacci events the FSM finds on the original future (shaded in expert colour).
    Row 3  gate weights over the same steps: filled = mean over all synthetic paths, lines = gate on the real path.
    """
    history = np.asarray(origin["history"], float)
    steps = len(origin["future"]) - 1
    start = len(history) - 1
    x_hist, x_fut = np.arange(len(history)), np.arange(start, start + steps + 1)
    real = scale(origin["future"], history)
    events = [e for e in detect_events(real) if e[0] != "Timeout"]
    variants = list(payloads)
    fig, axes = plt.subplots(3, len(variants), figsize=(7.4 * len(variants), 10.5), height_ratios=[2.2, 2.4, 1.5],
                             squeeze=False, sharey="row")
    random_path = scale(references["vasicek"][0], history)
    low, high = min(-.05, real.min(), random_path.min()), max(1.05, real.max(), random_path.max())
    for payload in payloads.values():
        paths, _ = _valid_paths(payload, history)
        if len(paths):
            band = np.quantile(paths, [.05, .95], axis=0)
            low, high = min(low, band[0].min()), max(high, band[1].max())
    clipped = low < -1.5 or high > 3
    low, high = max(low, -1.5), min(high, 3)
    pad = .04 * (high - low)
    for c, variant in enumerate(variants):
        payload = payloads[variant]
        paths, valid = _valid_paths(payload, history)
        if not len(paths):
            for r in range(3):
                _diverged(axes[r, c])
            axes[0, c].set_title(LABELS[variant])
            continue
        q = dict(zip(QUANTILES, np.quantile(paths, QUANTILES, axis=0)))
        mean = paths.mean(0)
        for r in (0, 1):
            ax = axes[r, c]
            if r == 0:
                ax.plot(x_hist, scale(history, history), color=PATH_COLORS["history"], linewidth=1.6, label="historical price")
            else:
                ax.plot(x_hist[-20:], scale(history, history)[-20:], color=PATH_COLORS["history"], linewidth=1.6)
            ax.fill_between(x_fut, q[.05], q[.95], color=FAN["outer"], linewidth=0, label="synthetic 5-95%")
            ax.fill_between(x_fut, q[.25], q[.75], color=FAN["inner"], linewidth=0, label="synthetic 25-75%")
            ax.plot(x_fut, paths[0], color=PATH_COLORS["synthetic"], linewidth=1, alpha=.9, label="one synthetic future")
            ax.plot(x_fut, mean, color=FAN["mean"], linewidth=2, label="synthetic mean")
            ax.plot(x_fut, q[.5], color=FAN["mean"], linewidth=1.4, linestyle="--", label="synthetic median")
            ax.plot(x_fut, random_path, color=PATH_COLORS["random"], linestyle="--", linewidth=1.4,
                    label="random synthetic (Vasicek)")
            ax.plot(x_fut, real, color=PATH_COLORS["original"], linewidth=2.2, label="original future")
            ax.scatter([start], [real[0]], color=PATH_COLORS["start"], zorder=6, s=28, label="SDE start")
            for level, label in zip(RATIOS, FIB_NAMES):
                ax.hlines(level, start, x_fut[-1], colors=PATH_COLORS["fib"], linestyles=(0, (4, 3)), linewidth=1,
                          alpha=.85, label="fixed Fibonacci levels" if level == 0 else None)
                ax.text(x_fut[-1] + 1.5, level, label, color=MUTED, fontsize=7.5, va="center")
            ax.set_ylim(low - pad, high + pad)
            if r == 1:
                for expert, level, entry, decision in events:
                    ax.axvspan(start + entry, start + decision, color=EXPERT_COLORS[expert], alpha=.18, linewidth=0)
                    ax.scatter(start + decision, real[decision], marker="v", s=70, color=EXPERT_COLORS[expert],
                               edgecolor=TEXT, linewidth=.8, zorder=7)
                ax.set_xlim(start - 20, x_fut[-1] + 8)
            else:
                ax.set_xlim(0, x_fut[-1] + 8)
            ax.set_ylabel("price scaled by history min / range" if c == 0 else "")
        valid_rate = valid.mean()
        axes[0, c].set_title(f"{LABELS[variant]}  |  {valid.sum()} synthetic paths"
                             + (f" ({1 - valid_rate:.0%} invalid)" if valid_rate < 1 else ""))
        axes[1, c].set_title("Zoom on the future; shaded = Fibonacci event on the original future"
                             + ("\n(y-axis clipped: some synthetic bands leave the view)" if clipped else ""))
        _date_tick(axes[0, c], start, origin["origin_date"])
        ax = axes[2, c]
        gates = np.asarray(payload["gates"], float)[valid][:, :steps]
        mean_gate = gates.mean(0)
        bottom = np.zeros(steps)
        xs = np.arange(start, start + steps)
        for k, expert in enumerate(EXPERTS):
            ax.fill_between(xs, bottom, bottom + mean_gate[:, k], color=EXPERT_COLORS[expert], alpha=.35,
                            edgecolor="white", linewidth=.8, step="post")
            bottom = bottom + mean_gate[:, k]
        real_gates = np.asarray(payload["real_gates"], float)[:steps]
        for k, expert in enumerate(EXPERTS):
            ax.plot(xs, real_gates[:, k], color=EXPERT_COLORS[expert], linewidth=1.8, drawstyle="steps-post")
        for expert, level, entry, decision in events:
            ax.axvline(start + decision - 1, color=EXPERT_COLORS[expert], linewidth=1.4, linestyle=":")
        ax.set_xlim(start - 20, x_fut[-1] + 8)
        ax.set_ylim(0, 1)
        ax.set_xlabel("step (history = 0..251, future = 251..351)")
        ax.set_ylabel("gate weight" if c == 0 else "")
        ax.set_title("Gate weights: fill = mean over synthetic paths, lines = on original future", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Patch(color=EXPERT_COLORS[e], alpha=.5) for e in EXPERTS]
    labels += [f"{e} expert / {ev} event" for e, ev in zip(EXPERTS, ("pullback", "breakout", "hover"))]
    handles += [Line2D([], [], color=MUTED, linestyle=":", linewidth=1.4)]
    labels += ["gate step that produced the event move"]
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.06))
    fig.suptitle(f"Synthetic futures vs original future: {origin['issue_id']} from {origin['origin_date']} "
                 f"({SET_LABELS[origin['set']]})", x=.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    if name:
        save(fig, s, name)
    return fig


def plot_spaghetti(payloads, origin, s, count=40, name=None):
    """Individual synthetic futures (not just their quantiles) to show how different they look."""
    history = np.asarray(origin["history"], float)
    real = scale(origin["future"], history)
    fig, axes = plt.subplots(1, len(payloads), figsize=(7.4 * len(payloads), 3.6), sharey=True, squeeze=False)
    for ax, (variant, payload) in zip(axes[0], payloads.items()):
        paths, _ = _valid_paths(payload, history)
        if not len(paths):
            _diverged(ax)
            continue
        for path in paths[:count]:
            ax.plot(path, color=VARIANT_COLORS[variant], linewidth=.6, alpha=.35)
        ax.plot(real, color=PATH_COLORS["original"], linewidth=2.2, label="original future")
        ax.plot(paths.mean(0), color=TEXT, linewidth=1.8, label="synthetic mean")
        for level in RATIOS:
            ax.axhline(level, color=PATH_COLORS["fib"], linestyle=(0, (4, 3)), linewidth=.8, alpha=.7)
        ax.set_title(f"{LABELS[variant]}: {min(count, len(paths))} individual synthetic futures")
        ax.set_xlabel("future step")
    axes[0, 0].set_ylabel("price scaled by history min / range")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    if name:
        save(fig, s, name)
    return fig


# ------------------------------------------------------------------ 4. closeness to the original future

def plot_error_vs_horizon(steps, s):
    rows = [("crps", "CRPS (lower = closer, log scale)", "median"),
            ("err_mean", "|synthetic mean - original| (log scale)", "median"),
            ("cover90", "Share of original inside 5-95% band", "mean"),
            ("cover50", "Share of original inside 25-75% band", "mean")]
    sets = [n for n in TEST_SETS if n in set(steps.set)]
    fig, axes = plt.subplots(len(rows), len(sets), figsize=(5.2 * len(sets), 2.9 * len(rows)), sharex=True,
                             sharey="row", squeeze=False)
    for c, name in enumerate(sets):
        frame = steps[steps.set.eq(name)]
        for r, (metric, title, how) in enumerate(rows):
            ax = axes[r, c]
            for gen in GENERATORS:
                sub = frame[frame.variant.eq(gen)]
                if sub.empty:
                    continue
                g = sub.groupby("step")[metric]
                center = g.median() if how == "median" else g.mean()
                ax.plot(center.index, center.to_numpy(), **_generator_line(gen), linewidth=1.8)
                if how == "median" and gen in VARIANTS:
                    ax.fill_between(center.index, g.quantile(.25), g.quantile(.75), color=VARIANT_COLORS[gen],
                                    alpha=.12, linewidth=0)
            if not metric.startswith("cover"):
                ax.set_yscale("log")  # errors span orders of magnitude when a few paths explode
            if metric.startswith("cover"):
                nominal = .9 if metric == "cover90" else .5
                ax.axhline(nominal, color=TEXT, linewidth=.9, linestyle="--")
                ax.text(1, nominal, " nominal", va="bottom", color=MUTED, fontsize=8)
                ax.set_ylim(0, 1)
            ax.set_title(title if c == 0 else "", loc="left")
            if r == 0:
                ax.set_title(f"{SET_LABELS[name]}\n{title}")
        axes[-1, c].set_xlabel("future step")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.005),
               title="lines = median over origins, band = interquartile range", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return save(fig, s, "08_error_and_coverage_vs_horizon")


def plot_pit(summary, s):
    sets = [n for n in TEST_SETS if n in set(summary.set)]
    fig, axes = plt.subplots(len(GENERATORS), len(sets), figsize=(4.6 * len(sets), 2.2 * len(GENERATORS)),
                             sharex=True, sharey=True, squeeze=False)
    bins = np.linspace(0, 1, 11)
    for c, name in enumerate(sets):
        for r, gen in enumerate(GENERATORS):
            ax = axes[r, c]
            values = summary[(summary.set == name) & (summary.variant == gen)].pit_terminal.dropna()
            ax.hist(values, bins=bins, density=True, color=VARIANT_COLORS[gen], alpha=.75, edgecolor="white")
            ax.axhline(1, color=TEXT, linewidth=.9, linestyle="--")
            tails = ((values < .05) | (values > .95)).mean() if len(values) else np.nan
            ax.set_title(f"{LABELS[gen]}" if c == 0 else "", fontsize=9)
            ax.text(.98, .92, f"{tails:.0%} outside 5-95%\n(ideal 10%)", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8, color=MUTED)
            if r == 0:
                ax.set_title(f"{SET_LABELS[name]}\n{LABELS[gen]}", fontsize=9)
        axes[-1, c].set_xlabel("PIT of the original terminal price")
    fig.suptitle("Where the original day-100 price falls inside the synthetic distribution (flat = calibrated, "
                 "U = too narrow, hump = too wide)", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, s, "09_pit_terminal")


def plot_paired_scatter(summary, s, metric="crps", a="baseline", b="regional_variance_gate_features"):
    sets = [n for n in TEST_SETS if n in set(summary.set)]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.8 * len(sets), 4.4), squeeze=False)
    for ax, name in zip(axes[0], sets):
        frame = summary[summary.set.eq(name) & summary.variant.isin([a, b])]
        pivot = frame.groupby(["ordinal", "variant"])[metric].mean().unstack().dropna()
        ax.scatter(pivot[a], pivot[b], s=12, color=MUTED, alpha=.6, edgecolor="none")
        low, high = np.nanpercentile(pivot.to_numpy(), [.5, 99.5])
        ax.plot([low, high], [low, high], color=TEXT, linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(FormatStrFormatter("%g"))
            axis.set_minor_formatter(NullFormatter())
        share = (pivot[b] < pivot[a]).mean()
        ax.set_title(f"{SET_LABELS[name]}\n{LABELS[b]} closer on {share:.0%} of origins")
        ax.set_xlabel(f"{metric}: {LABELS[a]}")
        ax.set_ylabel(f"{metric}: {LABELS[b]}")
    fig.tight_layout()
    return save(fig, s, f"10_paired_{metric}")


def plot_forest(paired, s, name="11_paired_tests"):
    """Mean paired difference (RV+features minus Original) with stock-cluster CIs and Holm-adjusted p-values."""
    metrics = list(dict.fromkeys(paired.metric))
    sets = [n for n in TEST_SETS if n in set(paired.set)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), .8 + .55 * len(sets)), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        frame = paired[paired.metric.eq(metric)].set_index("set").reindex(sets)
        y = np.arange(len(sets))[::-1]
        ax.errorbar(frame.mean_difference, y, xerr=[frame.mean_difference - frame.ci_low,
                                                    frame.ci_high - frame.mean_difference],
                    fmt="o", color=TEXT, ecolor=MUTED, capsize=3)
        ax.axvline(0, color=TEXT, linewidth=.8)
        for yi, row in zip(y, frame.itertuples()):
            ax.text(1.02, yi, f"p={row.p_holm:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                    color=MUTED)
        ax.set_yticks(y)
        ax.set_yticklabels([SET_LABELS[n] for n in sets] if metric == metrics[0] else [])
        scale_name = frame["scale"].dropna().iloc[0] if "scale" in frame and frame["scale"].notna().any() else ""
        ax.set_title(f"{metric} ({scale_name})")
    fig.suptitle("RV + gate features vs Original MoE per origin: log error ratio or difference (< 0 = RV smaller); "
                 "95% stock-bootstrap CI, Holm-adjusted p", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, s, name)


def plot_metric_by_year(table, s, metric, title, name):
    """table = metrics.summarise(..., by=('group', 'year', 'variant')) output."""
    groups = list(dict.fromkeys(table.group))
    fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 3.8), squeeze=False, sharey=True)
    for ax, group in zip(axes[0], groups):
        frame = table[table.group.eq(group) & table.metric.eq(metric)]
        years = sorted(frame.year.unique())
        width = .8 / len(GENERATORS)
        for i, gen in enumerate(GENERATORS):
            sub = frame[frame.variant.eq(gen)].set_index("year").reindex(years)
            xs = np.arange(len(years)) - .4 + width * (i + .5)
            ax.errorbar(xs, sub["mean"], yerr=[sub["mean"] - sub.ci_low, sub.ci_high - sub["mean"]], fmt="o",
                        color=VARIANT_COLORS[gen], label=LABELS[gen], capsize=2, markersize=6)
        ax.set_xticks(np.arange(len(years)))
        ax.set_xticklabels([str(y) for y in years])
        ax.set_title(group)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel(title)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return save(fig, s, name)


def plot_stylized(paths, s, metrics=("return_volatility", "excess_kurtosis", "maximum_drawdown", "abs_return_acf1",
                                     "terminal_return")):
    order = ["real", *GENERATORS]
    sets = [n for n in TEST_SETS if n in set(paths.set)]
    fig, axes = plt.subplots(len(sets), len(metrics), figsize=(3.3 * len(metrics), 2.9 * len(sets)), squeeze=False)
    for r, name in enumerate(sets):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            data = [paths[(paths.set == name) & (paths.variant == g)][metric].dropna() for g in order]
            box = ax.boxplot(data, showfliers=False, patch_artist=True, widths=.6)
            for patch, g in zip(box["boxes"], order):
                patch.set(facecolor=VARIANT_COLORS[g], alpha=.55, edgecolor=TEXT)
            for median in box["medians"]:
                median.set(color=TEXT)
            ax.set_xticks(range(1, len(order) + 1))
            ax.set_xticklabels([LABELS[g].split(" (")[0] for g in order], rotation=35, ha="right", fontsize=7.5)
            ax.set_title(metric.replace("_", " ") if r == 0 else "", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(SET_LABELS[name], fontsize=8.5)
    fig.suptitle("Do synthetic futures have the statistical character of real ones? (per path, 100 days)",
                 x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, s, "12_stylized_facts")


# ------------------------------------------------------------------ 5. Fibonacci interpretability

def plot_event_rates(rates, js, s):
    sets = [n for n in TEST_SETS if n in set(rates.set)]
    events = ["Bounce", "Break", "Hover", "Timeout"]
    order = ["real", *GENERATORS]
    fig, axes = plt.subplots(2, len(sets), figsize=(5.4 * len(sets), 6.4), squeeze=False, sharey="row")
    for c, name in enumerate(sets):
        ax = axes[0, c]
        width = .8 / len(order)
        for i, gen in enumerate(order):
            source = "real" if gen == "real" else "synthetic"
            sub = rates[(rates.set == name) & (rates.variant == gen) & (rates.source == source)].set_index("event")
            ax.bar(np.arange(len(events)) - .4 + width * (i + .5), sub.reindex(events).per_100, width * .92,
                   color=VARIANT_COLORS[gen], label=LABELS[gen])
        ax.set_xticks(range(len(events)))
        ax.set_xticklabels([f"{e}\n({ev})" for e, ev in zip(events, ("pullback", "breakout", "hover", "timeout"))])
        ax.set_title(f"{SET_LABELS[name]}\nFibonacci events per 100 steps")
        ax.grid(axis="x", visible=False)
        ax = axes[1, c]
        sub = js[js.set.eq(name)]
        for i, gen in enumerate(GENERATORS):
            vals = sub[sub.variant.eq(gen)].set_index("event").reindex(events[:3]).js_distance
            ax.bar(np.arange(3) - .4 + .2 * (i + .5), vals, .18, color=VARIANT_COLORS[gen], label=LABELS[gen])
        ax.set_xticks(range(3))
        ax.set_xticklabels(events[:3])
        ax.set_title("JS distance of event levels vs original")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(order), bbox_to_anchor=(.5, -.04))
    fig.suptitle("Fibonacci events on fixed levels: how often (top) and at which of the 7 levels (bottom; JS distance "
                 "0 = same level distribution as the original futures, 1 = disjoint)", x=.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, .03, 1, 1))
    return save(fig, s, "13_event_rates")


def plot_level_occupancy(hist, s):
    """hist = metrics.position_histograms(...): how often paths sit at each scaled price, vs the levels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for gen in ["real", *GENERATORS]:
        sub = hist[hist.variant.eq(gen)]
        if sub.empty:
            continue
        style_kw = dict(color=VARIANT_COLORS[gen], linestyle=LINESTYLES.get(gen, "-"), label=LABELS[gen],
                        linewidth=2.4 if gen == "real" else 1.6)
        pos = sub[sub.kind.eq("position")]
        axes[0].plot(pos.center, pos.density, **style_kw)
        near = sub[sub.kind.eq("distance")]
        axes[1].plot(near.center, near.density, **style_kw)
    for level in RATIOS:
        axes[0].axvline(level, color=PATH_COLORS["fib"], linestyle=(0, (4, 3)), linewidth=1)
    axes[0].set_xlabel("price scaled by history min / range (dashed = Fibonacci levels)")
    axes[0].set_title("Where future prices spend their time")
    axes[1].set_xlabel("signed distance to the nearest fixed level")
    axes[1].set_title("Do paths cluster at levels? (a peak at 0 would mean they do)")
    for ax in axes:
        ax.set_ylabel("density")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, s, "14_level_occupancy")


def plot_alignment_heatmaps(matrices, s, test_set, name):
    """Rows = event that actually happened, columns = expert; cell = gate weight at the event minus average weight."""
    variants = [v for v in VARIANTS if (test_set, v, "real") in matrices]
    sources = ["real", "synthetic"]
    fig, axes = plt.subplots(len(variants), 2, figsize=(12, 4.2 * len(variants)), squeeze=False, layout="constrained")
    vmax = max(np.nanmax(np.abs(matrices[(test_set, v, src)]["lift"][0])) for v in variants for src in sources
               if (test_set, v, src) in matrices) or .05
    for r, variant in enumerate(variants):
        for c, source in enumerate(sources):
            ax = axes[r, c]
            point = matrices.get((test_set, variant, source))
            if point is None:
                ax.set_visible(False)
                continue
            lift, mean = point["lift"][0], point["mean_at_event"][0]
            image = ax.imshow(lift, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            for i in range(3):
                for j in range(3):
                    if np.isfinite(lift[i, j]):
                        ax.text(j, i, f"{lift[i, j]:+.3f}\n({mean[i, j]:.2f})", ha="center", va="center",
                                fontsize=8.5, color="white" if abs(lift[i, j]) > .6 * vmax else TEXT)
                ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.6))
            ax.set_xticks(range(3))
            ax.set_xticklabels([f"{e}\nexpert" for e in EXPERTS])
            ax.set_yticks(range(3))
            ax.set_yticklabels([f"{e} event\n(n={int(n)})" for e, n in zip(EXPERTS, point["events"][0])])
            ax.grid(False)
            where = "original futures (gate on real windows)" if source == "real" else "synthetic paths (generating gate)"
            ax.set_title(f"{LABELS[variant]}\n{where}", fontsize=9.5)
    fig.colorbar(image, ax=axes, shrink=.6, label="weight at event minus average weight")
    fig.suptitle(f"Does the gate favour the matching expert? {SET_LABELS[test_set]}\n(cell = weight at the event "
                 "minus average weight, raw weight in brackets; the outlined diagonal should be positive)",
                 x=.01, ha="left", fontweight="bold")
    return save(fig, s, name)


def plot_alignment_summary(table, s):
    """table = alignment_summary(by=('set','variant','source')) rows; dot + stock-bootstrap CI."""
    stats = [("diag_lift", "Mean lift of the matching expert", 0),
             ("balanced_accuracy", "Winner expert = event (balanced acc.)", 1 / 3),
             ("nmi", "MI(event; winner) / H(event)", 0)]
    rows = [(n, src) for n in TEST_SETS for src in ("real", "synthetic") if ((table.set == n) & (table.source == src)).any()]
    fig, axes = plt.subplots(1, 3, figsize=(15, .9 + .5 * len(rows)), squeeze=False, sharey=True)
    for ax, (stat, title, ref) in zip(axes[0], stats):
        for i, variant in enumerate(VARIANTS):
            for y, (name, source) in enumerate(rows[::-1]):
                row = table[(table.set == name) & (table.source == source) & (table.variant == variant)]
                if row.empty:
                    continue
                row = row.iloc[0]
                yy = y + (i - .5) * .25
                ax.errorbar(row[stat], yy, xerr=[[row[stat] - row[stat + "_low"]], [row[stat + "_high"] - row[stat]]],
                            fmt="o", color=VARIANT_COLORS[variant], capsize=3,
                            label=LABELS[variant] if y == 0 else None)
        ax.axvline(ref, color=TEXT, linewidth=.9, linestyle="--")
        ax.set_title(title)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{SET_LABELS[n]}: {'original futures' if src == 'real' else 'synthetic paths'}"
                            for n, src in rows[::-1]], fontsize=8.5)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return save(fig, s, "16_alignment_summary")


def plot_event_aligned(aligned, base, s, name="17_event_aligned_gates"):
    """Average gate weights in the 5 steps around real Fibonacci events (seeds and test sets pooled)."""
    fig, axes = plt.subplots(len(VARIANTS), 3, figsize=(14, 3.2 * len(VARIANTS)), squeeze=False, sharey=True)
    for r, variant in enumerate(VARIANTS):
        for c, event in enumerate(EXPERTS):
            ax = axes[r, c]
            sub = aligned[aligned.variant.eq(variant) & aligned.event.eq(event)]
            means = sub.groupby("offset")[list(PROBS)].mean()
            for k, expert in enumerate(EXPERTS):
                ax.plot(means.index, means[PROBS[k]], color=EXPERT_COLORS[expert], marker="o", markersize=4,
                        label=f"{expert} expert")
                ax.axhline(base.loc[variant, PROBS[k]], color=EXPERT_COLORS[expert], linewidth=.9, linestyle="--")
            ax.axvline(-1, color=TEXT, linewidth=.9, linestyle=":")
            n_events = sub[sub.offset.eq(0)].shape[0]
            ax.set_title(f"{LABELS[variant]}: around {event} events (n={n_events})", fontsize=9.5)
            ax.set_xlabel("steps from the event decision")
            ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("gate weight on the real path")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Gate weight around real Fibonacci events: solid = mean at each offset, dashed = average weight "
                 "over all steps, dotted line = the gate that produced the decisive move", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, s, name)


def plot_gate_geometry(geometry, s, bins=21):
    """What the gate actually responds to: distance to the nearest level and the last move (real windows)."""
    fig, axes = plt.subplots(len(VARIANTS), 2, figsize=(13, 3.2 * len(VARIANTS)), squeeze=False, sharey=True)
    for r, variant in enumerate(VARIANTS):
        sub = geometry[geometry.variant.eq(variant)]
        for c, (column, label) in enumerate([("distance", "signed distance to nearest Fibonacci level (scaled)"),
                                             ("movement", "last daily move (scaled)")]):
            ax = axes[r, c]
            edges = np.unique(np.nanquantile(sub[column], np.linspace(0, 1, bins + 1)))
            groups = pd.cut(sub[column], edges, include_lowest=True)
            means = sub.groupby(groups, observed=True)[list(PROBS)].mean()
            centers = sub.groupby(groups, observed=True)[column].median().to_numpy()  # bin medians, not interval mids
            for k, expert in enumerate(EXPERTS):
                ax.plot(centers, means[PROBS[k]], color=EXPERT_COLORS[expert], marker="o", markersize=3.5, label=expert)
            ax.axvline(0, color=TEXT, linewidth=.8)
            ax.set_title(f"{LABELS[variant]}: gate vs {column}", fontsize=9.5)
            ax.set_xlabel(label + " (equal-count bins at their median)")
            ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("mean gate weight")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return save(fig, s, "18_gate_vs_geometry")


# ------------------------------------------------------------------ 6. gate over calendar time

def plot_timeline(timeline, issue_id, s, name=None):
    frame, events = timeline["frame"], timeline["events"]
    variants = [v for v in VARIANTS if f"{v}:{PROBS[0]}" in frame]
    fig, axes = plt.subplots(1 + len(variants), 1, figsize=(15, 3.2 + 1.8 * len(variants)), sharex=True,
                             height_ratios=[2.2] + [1] * len(variants))
    ax = axes[0]
    segments = [g for _, g in frame.groupby("segment")]
    for i, seg in enumerate(segments):
        ax.plot(seg.date, seg.price, color=PATH_COLORS["original"], linewidth=1.6,
                label="original price" if i == 0 else None)
    for seg in timeline["levels"]:
        for level in seg["prices"]:
            ax.hlines(level, seg["start"], seg["end"], colors=PATH_COLORS["fib"], linestyles=(0, (4, 3)),
                      linewidth=.8, alpha=.8)
        ax.axvline(seg["start"], color=MUTED, linewidth=.7, alpha=.6)
    for expert in EXPERTS:
        sub = events[events.event.eq(expert)] if not events.empty else events
        if not sub.empty:
            ax.scatter(sub.date, sub.price, marker="v", s=60, color=EXPERT_COLORS[expert], edgecolor=TEXT,
                       linewidth=.7, zorder=5, label=f"{expert} event")
    ax.set_ylabel("ClAdjLoc")
    ax.set_title(f"{issue_id}: 100-day test segments (grey lines = new origin; levels fixed per segment from its "
                 "252-day history)")
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    for ax, variant in zip(axes[1:], variants):
        for i, seg in enumerate(segments):
            bottom = np.zeros(len(seg))
            for k, expert in enumerate(EXPERTS):
                values = seg[f"{variant}:{PROBS[k]}"].to_numpy()
                ax.fill_between(seg.date, bottom, bottom + values, color=EXPERT_COLORS[expert], alpha=.75,
                                linewidth=0, step="post", label=expert if i == 0 else None)
                bottom = bottom + values
        for expert in EXPERTS:
            sub = events[events.event.eq(expert)] if not events.empty else events
            for date in getattr(sub, "date", []):
                ax.axvline(date, color=TEXT, linewidth=.8, linestyle=":")
        ax.set_ylim(0, 1)
        ax.set_ylabel("gate weight")
        ax.set_title(f"{LABELS[variant]}: gate on the real price (dotted = event decision day)", fontsize=9.5)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    return save(fig, s, name or f"19_timeline_{issue_id}")


def plot_periodic_alignment(periodic, s):
    fig, (ax, bars) = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True, height_ratios=[2, 1])
    for variant in VARIANTS:
        sub = periodic[periodic.variant.eq(variant)].sort_values("period")
        ax.fill_between(sub.period, sub.ci_low, sub.ci_high, color=VARIANT_COLORS[variant], alpha=.15, linewidth=0)
        ax.plot(sub.period, sub.lift, color=VARIANT_COLORS[variant], marker="o", markersize=5, label=LABELS[variant])
    ax.axhline(0, color=TEXT, linewidth=.9)
    ax.set_ylabel("weight on matching expert\nminus its average")
    ax.set_title("Gate-event alignment per quarter on original 2018-2020 futures (band = stock bootstrap 95% CI)")
    ax.legend(loc="upper left")
    first = periodic[periodic.variant.eq(list(VARIANTS)[0])].sort_values("period")
    bars.bar(first.period, first.events, width=60, color=MUTED)
    bars.set_ylabel("events")
    bars.set_title("Number of Fibonacci events per quarter (per seed)")
    fig.tight_layout()
    return save(fig, s, "20_alignment_per_quarter")


def plot_fan_gallery(index, sets, s, picks, seed=1, name="07_fan_gallery"):
    """Small multiples: many stocks and periods, each variant's 5-95% fan and mean against the original future."""
    origins = {(o["set"], o["ordinal"]): o for cohort in sets.values() for o in cohort}
    variants = [v for v in VARIANTS if v in set(index.variant)]
    fig, axes = plt.subplots(len(picks), len(variants), figsize=(6.2 * len(variants), 2.25 * len(picks)),
                             squeeze=False, sharey="row")
    for r, (test_set, ordinal) in enumerate(picks):
        origin = origins[(test_set, ordinal)]
        history = np.asarray(origin["history"], float)
        real = scale(origin["future"], history)
        tail = scale(history[-60:], history)
        for c, variant in enumerate(variants):
            ax = axes[r, c]
            row = index[(index.set == test_set) & (index.ordinal == ordinal) & (index.variant == variant)
                        & (index.seed == seed)]
            paths, _ = _valid_paths(load_npz(row.file.iloc[0]), history)
            x = np.arange(len(real))
            ax.plot(np.arange(-len(tail) + 1, 1), tail, color=PATH_COLORS["history"], linewidth=1.2)
            if not len(paths):
                _diverged(ax)
                continue
            ax.fill_between(x, *np.quantile(paths, [.05, .95], axis=0), color=FAN["outer"], linewidth=0)
            ax.fill_between(x, *np.quantile(paths, [.25, .75], axis=0), color=FAN["inner"], linewidth=0)
            ax.plot(x, paths.mean(0), color=FAN["mean"], linewidth=1.6)
            ax.plot(x, real, color=PATH_COLORS["original"], linewidth=1.8)
            for level in RATIOS:
                ax.axhline(level, color=PATH_COLORS["fib"], linestyle=(0, (4, 3)), linewidth=.7, alpha=.7)
            ax.set_title(f"{LABELS[variant]}: {origin['issue_id']} from {origin['origin_date']} ({test_set})"
                         if r == 0 else f"{origin['issue_id']} from {origin['origin_date']} ({test_set})", fontsize=8.5)
            ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], color=PATH_COLORS["history"], linewidth=1.2), Patch(color=FAN["outer"]),
               Patch(color=FAN["inner"]), Line2D([], [], color=FAN["mean"]),
               Line2D([], [], color=PATH_COLORS["original"]), Line2D([], [], color=PATH_COLORS["fib"], linestyle="--")]
    fig.legend(handles, ["last 60 history days", "synthetic 5-95%", "synthetic 25-75%", "synthetic mean",
                         "original future", "fixed Fibonacci levels"], loc="lower center", ncol=6,
               bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .02, 1, 1))
    return save(fig, s, name)
