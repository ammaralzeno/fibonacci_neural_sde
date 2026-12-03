"""Build publication plots from completed Experiment 5 summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from experiments.neural_SDE.end_to_end.artifacts import read_csv
from experiments.neural_SDE.end_to_end.config import GATE_INPUT_VARIANTS
from experiments.neural_SDE.end_to_end.paper_comparison import (
    PAPER_CLASSIFICATION, PAPER_FINANCIAL_GAPS_PP, PAPER_JS, financial_comparison,
)

EVENTS = ("Bounce", "Break", "Hover")
EXPERT_COLORS = ("#1769a0", "#ce5a2a", "#00836c")
COLORS = {
    "paper": "#29323f", "baseline": "#566578", "adaptive_entropy": "#b95181",
    "temperature": "#ad6c16", "regional_variance": "#00816e", "mutual_info": "#a75635",
    "MLP": "#627e47", "PatchTST": "#7d67a8", "Vasicek": "#856c5e",
    "baseline_gate_features": "#1769a0", "regional_variance_gate_features": "#9f4b77",
    "regional_variance_vol_only": "#b76810", "regional_variance_h_plus_features": "#5437a3",
}
LABELS = {
    "baseline": "Original MoE", "adaptive_entropy": "Adaptive entropy",
    "temperature": "Temperature scheduling", "regional_variance": "Regional variance",
    "mutual_info": "Mutual information", "baseline_gate_features": "Entropy + price features",
    "regional_variance_gate_features": "Regional variance + price features",
    "regional_variance_vol_only": "Regional variance + volatility",
    "regional_variance_h_plus_features": "Regional variance + original and price",
}
OLD_MOE = ("baseline", "adaptive_entropy", "temperature", "regional_variance", "mutual_info")
NEW_MOE = ("baseline", "regional_variance", *GATE_INPUT_VARIANTS)
METRICS = (
    ("mean_return", "Mean daily return"),
    ("return_volatility", "Daily-return volatility"),
    ("maximum_drawdown", "Maximum drawdown"),
)


def label(model):
    return LABELS.get(model, model)


def save_figure(fig, destination):
    temporary = destination.with_suffix(".pending.png")
    try:
        fig.savefig(temporary, dpi=145, bbox_inches="tight")
        temporary.replace(destination)
    finally:
        plt.close(fig)


def classifier_accuracy(studies, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    shares = (0., .25, .5, .75, 1.)
    paper = {share: test[0] for method, share, _, test, _ in PAPER_CLASSIFICATION if method in ("real_only", "baseline")}
    for ax, (source, name, models, comparable) in zip(axes, studies):
        scores = read_csv(source, "table2_classification.csv").pivot(
            index="variant", columns="synthetic_share", values="accuracy_mean")
        for variant in models:
            line = scores.loc[variant].reindex(shares).copy()
            line.loc[0.] = scores.loc["real_only", 0.]
            ax.plot(np.asarray(shares) * 100, line, color=COLORS[variant], label=label(variant),
                    marker="o", markersize=3.5, lw=2 if variant == "baseline" else 1.4)
        if comparable:
            ax.plot(np.asarray(shares) * 100, [paper[share] for share in shares], color=COLORS["paper"],
                    label="Published reference", ls="--", lw=1.5)
        ax.set(title=name, xlabel="Synthetic share of classifier training", ylabel="Accuracy on real test data (%)",
               xticks=np.asarray(shares) * 100, xticklabels=[f"{share:.0%}" for share in shares])
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="best", fontsize=7.6, frameon=False)
    save_figure(fig, destination)


def event_distance(studies, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for index, (ax, (source, name, models, _)) in enumerate(zip(axes, studies)):
        table = read_csv(source, "table1_fibonacci_js_summary.csv")
        values = table[table.horizon.eq(100)].pivot(index="variant", columns="event", values="mean")
        names = [label(model) for model in models]
        data = values.reindex(index=list(models), columns=EVENTS).to_numpy()
        if index == 0:
            paper_models = list(PAPER_JS)
            paper = np.array([[PAPER_JS[model][event] for event in EVENTS] for model in paper_models])
            data = np.vstack([paper, data])
            names = [f"Published {label(model)}" for model in paper_models] + names
            ax.axhline(len(paper_models) - .5, color="#607389", lw=1.5, zorder=3)
        cmap = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
        heat = ax.imshow(np.ma.masked_invalid(data), vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (r, c), value in np.ndenumerate(data):
            ax.text(c, r, f"{value:.3f}" if np.isfinite(value) else "—", ha="center", va="center",
                    fontsize=9, color="white" if value >= .68 else "#1c2a38")
        ax.set(title=name, xticks=range(3), xticklabels=EVENTS, yticks=range(len(names)), yticklabels=names)
    fig.colorbar(heat, ax=axes, shrink=.72, label="Jensen–Shannon distance")
    save_figure(fig, destination)


def event_frequencies(studies, destination):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey="row")
    for row, (source, name, models, _) in enumerate(studies):
        frame = read_csv(source, "quality_summary.csv")
        observed = frame[frame.horizon.eq(100)]
        for col, event in enumerate(EVENTS):
            ax = axes[row, col]
            rates = observed[observed.metric.eq(event + "_per_100")].set_index("variant").reindex(models)
            for i, sample in enumerate(rates.itertuples()):
                ax.plot([sample.real, sample.synthetic], [i, i], color="#acb7c1", lw=1.1)
            ax.scatter(rates.real, range(len(models)), color="#465568", s=20, label="Real", zorder=3)
            ax.scatter(rates.synthetic, range(len(models)), color="#00816e", s=20, label="Synthetic", zorder=3)
            upper = rates[["real", "synthetic"]].max().max()
            ax.set(title=event, xlim=(0, max(.01, 1.08 * upper)), ylim=(len(models) - .5, -.5),
                   yticks=range(len(models)), yticklabels=[label(model) for model in models],
                   xlabel="Events per 100 trading days")
            ax.grid(axis="x", alpha=.19)
            if col == 0:
                ax.set_ylabel(name, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save_figure(fig, destination)


def trajectory_fidelity(studies, destination):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey="row")
    for row, (source, name, models, _) in enumerate(studies):
        gaps = financial_comparison(source).pivot(index="variant", columns="metric", values="absolute_mean_gap_pp")
        names = list(models)
        if row == 0:
            names.insert(0, "paper")
            gaps.loc["paper"] = pd.Series(PAPER_FINANCIAL_GAPS_PP["baseline"])
        for col, (metric, heading) in enumerate(METRICS):
            ax = axes[row, col]
            metric_values = gaps.reindex(index=names)[metric]
            for i, (model, value) in enumerate(metric_values.items()):
                if pd.isna(value):
                    continue
                ax.hlines(i, 0, value, color=COLORS[model], linewidth=1.25, alpha=.7)
                ax.plot(value, i, "o", color=COLORS[model], markersize=4)
                ax.annotate(f"{value:.3f}", (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
            maximum = metric_values.max()
            ax.set(title=heading, xlim=(0, max(.001, maximum * 1.28)), ylim=(len(names) - .5, -.5),
                   yticks=range(len(names)), yticklabels=["Published Original MoE" if m == "paper" else label(m) for m in names],
                   xlabel="Absolute mean gap (pp)")
            ax.grid(axis="x", alpha=.19)
            if col == 0:
                ax.set_ylabel(name, fontsize=8)
    save_figure(fig, destination)


def expert_utilization(studies, destination):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.1), layout="constrained", sharex=True, sharey="row")
    keys = [f"p_{event.lower()}" for event in EVENTS]
    for row, (source, name, models, _) in enumerate(studies):
        frame = read_csv(source, "quality_summary.csv")
        frame = frame[frame.horizon.eq(100) & frame.metric.isin(keys)]
        for col, series in enumerate(("real", "synthetic")):
            ax = axes[row, col]
            chart = frame.pivot(index="variant", columns="metric", values=series)
            chart = chart.reindex(index=models, columns=keys)
            left = np.zeros(len(chart))
            for k, color in zip(keys, EXPERT_COLORS):
                widths = chart[k].fillna(0).to_numpy()
                ax.barh(range(len(chart)), widths, left=left, color=color, height=.65)
                left += widths
            ax.set(title=f"{name} · {series} prices", xlim=(0, 1), ylim=(len(models) - .5, -.5),
                   yticks=range(len(models)), yticklabels=[label(model) for model in models])
            if row == 1:
                ax.set_xlabel("Mean soft gate weight")
    handles = [Patch(color=color, label=event) for color, event in zip(EXPERT_COLORS, EVENTS)]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    save_figure(fig, destination)


def build_visuals(older, newer, destination, finished):
    destination.mkdir(parents=True, exist_ok=True)
    old_title = "Earlier paper-scale run"
    new_title = "New paper-scale run" if finished else "Two-stock integration run"
    study = (newer, new_title, NEW_MOE, finished)
    financial_note = ("Absolute gap between the real and synthetic cross-stock means at 100 steps. Smaller values "
                      "are closer. Each panel uses its own percentage-point scale. Published reference points are "
                      "for the original MoE.")
    if not finished:
        financial_note += (" The takeaways for the two-stock run use mean absolute errors across forecast origins, "
                           "a different measure.")
    charts = [
        ("classification_accuracy.png", "Does the synthetic data help the classifier?",
         "Mean accuracy at each synthetic training share. The 0% point is the shared real-only control. "
         "Each panel has its own accuracy scale. The published results are overlaid on the paper-scale panels.",
         classifier_accuracy, (older, old_title, OLD_MOE, True)),
        ("fibonacci_event_distance.png", "Do the simulated paths interact with Fibonacci levels like real prices?",
         "100-step Jensen–Shannon distance across the seven event locations, conditional on event type. "
         "Lower is closer. A dash means the distance was undefined because a sample had no events of that type. "
         "Event frequency is a separate measurement.",
         event_distance, (older, old_title, (*OLD_MOE, "MLP", "PatchTST", "Vasicek"), True)),
        ("fibonacci_event_frequency.png", "How often do Bounce, Break and Hover occur?",
         "Stock-averaged events per 100 trading days. Each line connects the observed and simulated frequency "
         "for one variant. This complements the event-location distances above.",
         event_frequencies, (older, old_title, OLD_MOE, True)),
        ("financial_fidelity.png", "How close are the generated return, volatility and drawdown statistics?",
         financial_note,
         trajectory_fidelity, (older, old_title, ("baseline", "regional_variance", "temperature", "MLP", "PatchTST"), True)),
        ("expert_utilization.png", "Do real and synthetic paths use the experts similarly?",
         "Mean soft gate weights on real and synthetic trajectory windows at 100 steps. Different weights show a change "
         "in routing. Event distances and classification show how that change carried through to the generated data.",
         expert_utilization, (older, old_title, OLD_MOE, True)),
    ]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        for filename, _, _, build, older_study in charts:
            build((older_study, study), destination / filename)
    return [(Path("figures") / filename, title, caption) for filename, title, caption, _, _ in charts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier-run", required=True, type=Path, help="Completed reference run at paper scale")
    parser.add_argument("--gate-input-run", required=True, type=Path, help="Completed fixed-cohort gate-input run")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination for the five charts")
    args = parser.parse_args()
    manifests = [json.loads((run / "manifest.json").read_text(encoding="utf-8"))
                 for run in (args.earlier_run, args.gate_input_run)]
    if any(manifest["status"] != "complete" for manifest in manifests):
        parser.error("Both input runs must be complete")
    config = manifests[1]["configuration"]
    finished = config.get("protocol") == "paper_comparable" and config["classifier_samples"] == 60000
    build_visuals(args.earlier_run, args.gate_input_run, args.output_dir, finished)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
