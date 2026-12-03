"""Published values transcribed from the local PDF; never treat them as new runs."""
import html
import json
from pathlib import Path

import pandas as pd

from .artifacts import read_csv

PAPER_JS = {
    "baseline": {"Bounce": .04, "Break": .13, "Hover": .11},
    "MLP": {"Bounce": .11, "Break": .19, "Hover": .18},
    "Vasicek": {"Bounce": .30, "Break": .42, "Hover": .42},
}
PAPER_FINANCIAL_GAPS_PP = {
    "baseline": {"mean_return": .004, "return_volatility": .241, "maximum_drawdown": 4.097},
    "MLP": {"mean_return": .126, "return_volatility": 1.355, "maximum_drawdown": 9.409},
}
# Model, synthetic share, train mean/std, test mean/std, full row-normalized confusion mean/std.
PAPER_CLASSIFICATION = [
    ("real_only", 0., (62.78, .14), (61.88, .25),
     [(67.3,3.9),(22.7,3.7),(10.,1.2),(25.8,3.9),(48.1,3.9),(26.1,2.3),(8.8,1.7),(21.,2.1),(70.2,2.3)]),
    ("baseline", .25, (62.23,.20), (61.87,.33),
     [(67.8,3.1),(22.1,4.),(10.1,1.9),(26.1,3.2),(47.4,6.),(26.5,4.4),(8.9,1.2),(20.7,4.1),(70.4,4.)]),
    ("baseline", .5, (62.12,.21), (61.85,.29),
     [(70.9,2.2),(19.,2.7),(10.1,1.5),(29.4,2.5),(44.2,4.7),(26.5,3.6),(10.,1.),(19.5,3.4),(70.5,3.3)]),
    ("baseline", .75, (61.97,.15), (61.86,.32),
     [(69.7,3.3),(19.4,3.9),(10.9,1.3),(28.,3.3),(43.4,5.6),(28.5,3.2),(9.6,1.3),(18.,3.3),(72.5,2.7)]),
    ("baseline", 1., (61.70,.09), (61.83,.18),
     [(70.6,2.7),(18.7,2.6),(10.7,.8),(29.,2.9),(43.2,3.3),(27.8,1.9),(9.8,1.),(18.6,1.8),(71.6,1.6)]),
    ("MLP", 1., (60.34,.07), (61.54,.24),
     [(69.8,2.3),(19.,2.1),(11.3,1.1),(28.4,2.6),(41.9,3.1),(29.7,2.6),(9.5,1.1),(17.3,2.2),(73.2,2.4)]),
    ("PatchTST", 1., (61.62,.13), (61.70,.28),
     [(68.7,3.6),(20.4,2.9),(10.9,1.4),(27.3,3.9),(43.5,3.8),(29.2,3.2),(9.4,1.8),(17.7,2.3),(72.9,2.9)]),
]
LABELS = ["DnTouch", "NoTouch", "UpTouch"]


def paper_reference(cfg):
    """Require a separate completed, size-matched run for optional paper tables."""
    if not cfg.get('paper_reference_run'):
        return None
    root = Path(cfg['paper_reference_run']).resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    source, counts = manifest['configuration'], manifest.get('prepared_counts', {})
    matched = (manifest['status'] == 'complete' and source.get('protocol') == 'paper_comparable'
               and source.get('cohort_scope') == 'sample' and source['classifier_samples'] == 60000
               and len(source['classifier_seeds']) == 10 and 100 in source['horizons']
               and counts.get('generator_stocks') == 50 and counts.get('classifier_test_stocks') == 500
               and counts.get('table1_origins') == 500 and counts.get('financial_origins') == 10000)
    if not matched:
        raise ValueError('Paper reference must be a completed 50-generator-stock / 500-test-stock / 60k matched run')
    return root


def formatted(mean, std):
    if pd.isna(mean):
        return "not available"
    return f"{mean:.2f} +/- {std:.2f}" if pd.notna(std) else f"{mean:.2f} (one run)"


def financial_comparison(root):
    """Report the PDF's absolute cross-stock mean gaps in percentage points."""
    try:
        quality = read_csv(root, "quality_summary.csv")
    except (FileNotFoundError, KeyError):
        return pd.DataFrame()
    metrics = list(PAPER_FINANCIAL_GAPS_PP["baseline"])
    rows = []
    for row in quality[quality.horizon.eq(100) & quality.metric.isin(metrics)].itertuples():
        published = PAPER_FINANCIAL_GAPS_PP.get(row.variant, {}).get(row.metric)
        gap = abs(row.synthetic - row.real) * 100
        rows.append(dict(variant=row.variant, metric=row.metric, stocks=row.stocks,
                         real_percent=row.real * 100, synthetic_percent=row.synthetic * 100,
                         absolute_mean_gap_pp=gap, paper_same_method_gap_pp=published,
                         paper_original_moe_gap_pp=PAPER_FINANCIAL_GAPS_PP["baseline"][row.metric]))
    return pd.DataFrame(rows)


def export_comparison(run_dir, output):
    """Compare existing complete results; no training or mutation of the source run."""
    root, output = Path(run_dir).resolve(), Path(output).resolve()
    if root == output:
        raise ValueError("Comparison output must be separate from the source run")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Only completed runs can be compared with the paper")
    cfg = manifest["configuration"]
    output.mkdir(parents=True, exist_ok=True)
    table1 = read_csv(root, "table1_fibonacci_js_summary.csv")
    table2 = read_csv(root, "table2_classification.csv")
    table3 = read_csv(root, "table3_confusion.csv")
    js_rows, classification, confusions = [], [], []
    for variant, events in PAPER_JS.items():
        for event, published in events.items():
            g = table1[(table1.variant == variant) & (table1.horizon == 100) & (table1.event == event)]
            ours = g.iloc[0] if len(g) else None
            js_rows.append(dict(model=variant, event=event, paper=published,
                                ours_mean=ours["mean"] if ours is not None else float("nan"),
                                ours_std=ours["std"] if ours is not None else float("nan"),
                                ours_minus_paper=(ours["mean"]-published) if ours is not None else float("nan")))
    for variant, share, train, test, cells in PAPER_CLASSIFICATION:
        g = table2[(table2.variant == variant) & (table2.synthetic_share == share)]
        ours = g.iloc[0] if len(g) else None
        row = dict(model=variant, synthetic_share=share, paper_train=formatted(*train), paper_test=formatted(*test),
                   ours_train=formatted(ours.train_accuracy_mean, ours.train_accuracy_std) if ours is not None else "not available",
                   ours_test=formatted(ours.accuracy_mean, ours.accuracy_std) if ours is not None else "not available",
                   test_difference_pp=ours.accuracy_mean-test[0] if ours is not None else float("nan"))
        classification.append(row)
        for actual in range(3):
            row = dict(model=variant, synthetic_share=share, actual=LABELS[actual])
            for predicted in range(3):
                pm, ps = cells[3*actual+predicted]
                a = table3[(table3.variant == variant) & (table3.synthetic_share == share) &
                           (table3.actual == actual) & (table3.predicted == predicted)]
                row["paper_"+LABELS[predicted]] = formatted(pm, ps)
                row["ours_"+LABELS[predicted]] = formatted(a.iloc[0]["mean"], a.iloc[0]["std"]) if len(a) else "not available"
            confusions.append(row)
    tables = {"table1_comparison": pd.DataFrame(js_rows), "table2_comparison": pd.DataFrame(classification),
              "table3_comparison": pd.DataFrame(confusions)}
    financial = financial_comparison(root)
    if not financial.empty:
        tables["financial_statistics_comparison"] = financial
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    supplements = table2[~table2.variant.isin(["baseline", "real_only", "MLP", "PatchTST"])].copy()
    moe_accuracy = {share: test[0] for variant, share, _, test, _ in PAPER_CLASSIFICATION if variant == "baseline"}
    supplements["paper_original_moe_accuracy"] = supplements.synthetic_share.map(moe_accuracy)
    supplements["vs_paper_original_moe_pp"] = supplements.accuracy_mean - supplements.paper_original_moe_accuracy
    supplements.to_csv(output / "gating_additions_classification.csv", index=False)
    counts = manifest.get("prepared_counts", {})
    comparable = (cfg.get("protocol") == "paper_comparable" and cfg["classifier_samples"] == 60000
                  and cfg.get("cohort_scope") == "sample" and counts.get("generator_stocks") == 50
                  and counts.get("classifier_test_stocks") == 500 and counts.get("table1_origins") == 500)
    note = ("This run matches the documented sample budgets and periods. It remains a paper-comparable replication, "
            "not an exact numerical reproduction: original stock IDs/seeds and classifier validation are unspecified."
            if comparable else
            "These are descriptive comparisons only. The existing run uses different cohorts/splits and training budget; "
            "differences cannot be attributed solely to the gating additions.")
    provenance = dict(source_run=str(root), configuration=cfg, paper="Fibonacci_Neural_SDE.pdf, Tables 1-3",
                      comparison_status=note, generator_repeats=len(cfg["generator_seeds"]),
                      classifier_repeats=len(cfg["classifier_seeds"]), classifier_samples=cfg["classifier_samples"])
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Paper comparison</title>",
             "<style>body{font:15px system-ui;max-width:1400px;margin:30px auto;padding:20px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:6px;font-size:12px}.scroll{overflow:auto}</style></head><body>",
             "<h1>Fibonacci Neural SDE: published versus current results</h1>", f"<p><b>{html.escape(note)}</b></p>",
             f"<p>Current classifier training budget: {cfg['classifier_samples']:,}; published budget: 60,000. "
             f"Current generator seeds: {len(cfg['generator_seeds'])}; classifier seeds: {len(cfg['classifier_seeds'])}. "
             "The paper reports ten classifier repeats; current standard deviations may also span generator seeds.</p>",
             "<p>Table 1: lower JS distance is better. Table 2 differences are percentage points. "
             "Table 3 rows are actual classes and columns are predicted classes. All nine cells are retained. "
             "No significance test against rounded published aggregates is claimed.</p>"]
    markdown = ["# Published versus current results", "", note, "",
                f"Source run: {root}", f"Classifier budget: {cfg['classifier_samples']:,} versus published 60,000.", ""]
    for name, frame in tables.items():
        parts += [f"<h2>{name.replace('_',' ').title()}</h2><div class='scroll'>",
                  frame.to_html(index=False, float_format=lambda x:f"{x:.4f}"), "</div>"]
        markdown += [f"## {name}", "", "| " + " | ".join(frame.columns) + " |",
                     "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
        for row in frame.itertuples(index=False, name=None):
            markdown.append("| " + " | ".join(f"{v:.4f}" if isinstance(v,float) else str(v) for v in row) + " |")
        markdown.append("")
    parts += ["<h2>Gating additions (no directly corresponding published rows)</h2>", supplements.to_html(index=False), "</body></html>"]
    (output / "comparison.html").write_text("\n".join(parts), encoding="utf-8")
    (output / "comparison.md").write_text("\n".join(markdown), encoding="utf-8")
    return output / "comparison.html"
