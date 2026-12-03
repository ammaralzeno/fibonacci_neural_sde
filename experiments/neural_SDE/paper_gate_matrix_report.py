"""Publish comparable results as the paper-scale matrix batches finish."""
from html import escape
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .end_to_end.artifacts import read_csv
from .end_to_end.measurements import holm
from .end_to_end.paper_comparison import PAPER_CLASSIFICATION, financial_comparison


RECIPES = {
    "baseline": "Original entropy", "adaptive_entropy": "Adaptive entropy",
    "temperature": "Temperature scheduling", "regional_variance": "Regional variance",
    "mutual_info": "Mutual information", "adaptive_entropy_temperature": "Adaptive entropy + temperature",
}
INPUT_LABELS = {
    "original": "Original inputs", "price_only": "Price features only", "vol_only": "Volatility only",
    "original_plus_price": "Original + price", "original_plus_vol": "Original + volatility",
}
SHARES = (0., .25, .5, .75, 1.)
PAPER = {share: test[0] for name, share, _, test, _ in PAPER_CLASSIFICATION if name in ("real_only", "baseline")}


def paired_sign_probability(differences):
    """Exact two-sided paired sign-flip p-value for the ten classifier seeds."""
    data = np.asarray(differences, dtype=float)
    if data.size != 10 or not np.isfinite(data).all():
        return np.nan
    assignments = np.asarray(list(product((-1, 1), repeat=len(data))))
    return float((np.abs(assignments @ data) >= abs(data.sum()) - 1e-12).mean())


def collect(root):
    status = json.loads((root / "matrix_status.json").read_text(encoding="utf-8"))
    cells = status["variants"]
    sources = {}
    models = {}
    for variant, name in status["source_runs"].items():
        source = Path(name)
        if source not in sources:
            manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            sources[source] = None
            if manifest["status"] == "complete":
                sources[source] = (
                    read_csv(source, "classifier_runs.csv"),
                    read_csv(source, "table1_fibonacci_js_summary.csv"),
                    financial_comparison(source),
                    read_csv(source, "quality_summary.csv"),
                )
        if sources[source] is not None:
            models[variant] = sources[source]
    samples = {}
    for variant, (fits, _, _, _) in models.items():
        samples[variant] = fits[fits.variant.eq(variant)].copy()
    real = np.nan
    if "baseline" in models:
        fit = models["baseline"][0]
        real = fit[fit.variant.eq("real_only")].accuracy.mean() * 100
    rows = []
    for name, cell in cells.items():
        fits, controls = samples.get(name), samples.get(cell["recipe"])
        for share in SHARES[1:]:
            trial = fits[fits.synthetic_share.eq(share)] if fits is not None else pd.DataFrame()
            accuracy = trial.accuracy.mean() * 100 if len(trial) else np.nan
            macro_f1 = trial.macro_f1.mean() * 100 if len(trial) else np.nan
            delta, p = np.nan, np.nan
            if len(trial) and controls is not None:
                matched = controls[controls.synthetic_share.eq(share)]
                pair = trial.merge(matched, on=["generator_seed", "classifier_seed"],
                                   validate="one_to_one", suffixes=("", "_control"))
                if len(trial) == len(matched) == len(pair) == 10:
                    differences = pair.accuracy - pair.accuracy_control
                    delta = differences.mean() * 100
                    if cell["inputs"] != "original":
                        p = paired_sign_probability(differences)
            rows.append(dict(variant=name, recipe=cell["recipe"], gate_inputs=cell["inputs"],
                             synthetic_share=share, classifier_repeats=len(trial), accuracy_pct=accuracy, macro_f1_pct=macro_f1,
                             improvement_pp=delta, published_accuracy_pct=PAPER[share],
                             versus_paper_pp=accuracy - PAPER[share], paired_p_value=p))
    scores = pd.DataFrame(rows)
    scores["holm_p_value"] = np.nan
    if status["status"] == "complete":
        eligible = scores.paired_p_value.notna()
        if eligible.sum() != (len(cells) - len(RECIPES)) * (len(SHARES) - 1):
            raise ValueError("Some completed gate variants lack ten paired classifier repeats")
        scores.loc[eligible, "holm_p_value"] = holm(scores.loc[eligible, "paired_p_value"])
    paths = []
    for variant, (_, events, finance, quality) in models.items():
        for r in events[events.variant.eq(variant) & events.horizon.eq(100)].itertuples():
            paths.append(dict(variant=variant, metric="JS distance: " + r.event, value=r.mean))
        for r in finance[finance.variant.eq(variant)].itertuples():
            paths.append(dict(variant=variant, metric=r.metric + " mean gap (pp)", value=r.absolute_mean_gap_pp,
                              real=r.real_percent, synthetic=r.synthetic_percent))
        diagnostic = quality[quality.variant.eq(variant) & quality.horizon.eq(100) &
                             (quality.metric.str.startswith("p_") |
                              quality.metric.isin(["Bounce_per_100", "Break_per_100", "Hover_per_100",
                                                   "switches_per_100", "entropy", "ambiguous_fraction"]))]
        for r in diagnostic.itertuples():
            paths.append(dict(variant=variant, metric=r.metric, value=r.absolute_error, real=r.real,
                              synthetic=r.synthetic))
    return status, real, scores, pd.DataFrame(paths, columns=["variant", "metric", "value", "real", "synthetic"])


def atomic_write(path, body):
    pending = path.with_suffix(path.suffix + ".matrix-pending")
    pending.write_text(body, encoding="utf-8")
    pending.replace(path)


def takeaways(scores):
    full = scores[(scores.synthetic_share.eq(1)) & scores.gate_inputs.ne("original") &
                  scores.accuracy_pct.notna() & scores.improvement_pp.notna()]
    if full.empty:
        return "Paper-scale accuracy results will appear here as each batch finishes."
    winner = full.loc[full.accuracy_pct.idxmax()]
    wording = (f"At 100% synthetic training, {RECIPES[winner.recipe]} with "
               f"{INPUT_LABELS[winner.gate_inputs].lower()} had the highest measured new-gate accuracy so far "
               f"({winner.accuracy_pct:.3f}%). Its change versus the same regularizer with the original gate inputs "
               f"was {winner.improvement_pp:+.3f} percentage points. The difference versus the published original "
               f"MoE was {winner.versus_paper_pp:+.3f} points.")
    if pd.notna(winner.holm_p_value):
        wording += f" Its Holm-adjusted paired p-value was {winner.holm_p_value:.3f}."
    improvement = full.loc[full.improvement_pp.idxmax()]
    if improvement.variant != winner.variant:
        wording += (f" The largest measured change versus a matched regularizer was "
                    f"{improvement.improvement_pp:+.3f} points for {RECIPES[improvement.recipe]} "
                    f"with {INPUT_LABELS[improvement.gate_inputs].lower()}.")
    return wording


def publish(review, matrix_root):
    state, real, scores, paths = collect(matrix_root)
    scores.to_csv(matrix_root / "classification.csv", index=False)
    paths.to_csv(matrix_root / "trajectory_statistics.csv", index=False)
    if review is None:
        return
    link = Path(os.path.relpath(matrix_root, review)).as_posix()
    observed = int(scores.groupby("variant").accuracy_pct.count().eq(4).sum())
    overview = f"Status: {state['status'].replace('_', ' ')}. {observed} of {len(state['variants'])} combinations have paper-scale results."
    if state.get("active_batch"):
        overview += f" Current batch: {RECIPES[state['active_batch']]}."
    if pd.notna(real):
        overview += f" The shared real-only control scored {real:.3f}% at 0% synthetic training."
    description = ("Each row specifies a regularizer and its gate input. Accuracy is measured on the same real "
                   "test cohort. Changes are against that regularizer with the original gate inputs. "
                   "The CSV includes differences from the published results. Missing cells are pending. "
                   "The paired significance tests are adjusted together after the entire matrix finishes.")
    display = scores.copy()
    display["score"] = [f"{value:.3f}% ({delta:+.3f} pp)" if pd.notna(value) and pd.notna(delta) else "Pending"
                        for value, delta in zip(display.accuracy_pct, display.improvement_pp)]
    wide = display.pivot(index=["recipe", "gate_inputs"], columns="synthetic_share", values="score")
    wide = wide.reindex(pd.MultiIndex.from_product([RECIPES, INPUT_LABELS], names=wide.index.names))
    wide = wide.rename(index={**RECIPES, **INPUT_LABELS}, columns=lambda s: f"{s:.0%}").reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={"recipe": "Regularizer", "gate_inputs": "Gate input"})
    links = {"Classification CSV": "classification.csv", "Trajectory statistics CSV": "trajectory_statistics.csv",
             "Run status": "matrix_status.json"}
    for suffix in ("html", "md"):
        path = review / f"comparison.{suffix}"
        if not path.is_file():
            continue
        doc = path.read_text(encoding="utf-8")
        start, end = "<!-- paper-gate-matrix:start -->", "<!-- paper-gate-matrix:end -->"
        if start in doc:
            left = doc.index(start)
            doc = doc[:left] + doc[doc.index(end, left) + len(end):].lstrip("\n")
        messages = [overview, description, takeaways(scores)]
        if suffix == "html":
            doc = doc.replace('<a href="#experiment5-visuals">Experiment 5 visuals</a></nav>',
                              '<a href="#experiment5-visuals">Experiment 5 visuals</a> | '
                              '<a href="#paper-gate-matrix">Full gate-input matrix</a></nav>')
            body = ('<section id="paper-gate-matrix"><h2>Full paper-scale gate-input matrix</h2>' +
                    "".join(f"<p>{escape(text)}</p>" for text in messages) +
                    "<p>" + " · ".join(f'<a href="{escape(link)}/{file}">{name}</a>' for name, file in links.items()) +
                    "</p><div class=\"scroll\">" + wide.to_html(index=False, border=0) + "</div></section>")
            doc = doc.replace("</body></html>", f"{start}\n{body}\n{end}\n</body></html>", 1)
        else:
            table = ["| " + " | ".join(wide.columns) + " |", "| " + " | ".join("---" for _ in wide.columns) + " |"]
            table += ["| " + " | ".join(row) + " |" for row in wide.itertuples(index=False, name=None)]
            body = "\n\n".join(["## Full paper-scale gate-input matrix", *messages,
                                 " · ".join(f"[{name}]({link}/{file})" for name, file in links.items()),
                                 "\n".join(table)])
            doc = f"{doc.rstrip()}\n\n{start}\n{body}\n{end}\n"
        atomic_write(path, doc)
