"""Add numerical winners to the saved Tables 1-3 gallery without rerunning models."""
from pathlib import Path
import json
import pandas as pd

from .artifacts import read_csv
from experiments.neural_SDE.end_to_end.paper_comparison import PAPER_JS, PAPER_CLASSIFICATION

NAMES = {'baseline':'Original MoE','adaptive_entropy':'Adaptive entropy',
         'temperature':'Temperature scheduling','regional_variance':'Regional variance',
         'mutual_info':'Mutual information','MLP':'MLP','PatchTST':'PatchTST',
         'baseline_gate_features':'Entropy + price features',
         'regional_variance_gate_features':'Regional variance + price features',
         'regional_variance_vol_only':'Regional variance + volatility only',
         'regional_variance_h_plus_features':'Regional variance + h + price',
         'Vasicek':'Vasicek','real_only':'Real only'}


def value(mean, std=None):
    return f'{mean:.2f} ± {std:.2f}%' if std is not None and pd.notna(std) else f'{mean:.2f}% (one run)'


def table(rows):
    return pd.DataFrame(rows).to_html(index=False, escape=True, classes='results', border=0)


def build(root, output_root=None):
    ROOT = Path(root)
    OUT = Path(output_root if output_root is not None else ROOT) / "table_visualizations"
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["configuration"]
    js = read_csv(ROOT, 'table1_fibonacci_js_summary.csv')
    scores = read_csv(ROOT, 'table2_classification.csv')
    confusion = read_csv(ROOT, 'table3_confusion.csv')
    parts = ['''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tables 1-3: all methods and numerical winners</title>
<style>body{margin:0;background:#eef2f6;color:#172c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1800px;margin:auto;padding:28px}section{background:white;padding:24px;margin:24px 0;border-radius:10px}
h1{margin-bottom:8px}h2{margin-top:0}img{display:block;width:100%;height:auto;margin:24px auto}
.scroll{overflow-x:auto}.results{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:10px 12px;border-bottom:1px solid #dae2eb;text-align:left}th{background:#edf3f9}
.note{color:#475b70;font-size:14px}a{color:#12609a}</style></head><body><main>
<h1>Tables 1-3: all methods versus the original paper</h1>
<p><a href="tables_1_2_3_all_methods.pdf">Download the three-table PDF</a></p>
<p class="note">Winners below are the highest or lowest observed means among all tested methods, selected separately for each metric.
They are descriptive comparisons, not significance claims. Classification comparisons keep the synthetic share fixed;
positive percentage-point differences favour ours. The paper's stock identities, seeds and classifier validation split are unspecified.</p>''']

    protocol = "Paper-comparable budgets requested" if cfg.get("protocol") == "paper_comparable" else "Different protocol: descriptive comparison only"
    parts.append(f'<p class="note">{protocol}. Training budget: {cfg["classifier_samples"]:,}; classifier repeats: {len(cfg["classifier_seeds"])}; generator seeds: {len(cfg["generator_seeds"])}. Missing variability is shown as one run.</p>')
    rows=[]
    for event in ['Bounce','Break','Hover']:
        candidates=js[(js.event==event)&(js.horizon==100)]
        candidates=candidates.dropna(subset=['mean'])
        if candidates.empty:
            rows.append({'Event': event, 'Our numerical winner': 'Not available at 100 steps'})
            continue
        ours=candidates.loc[candidates['mean'].idxmin()]
        published=min(PAPER_JS,key=lambda m:PAPER_JS[m][event])
        paper=PAPER_JS[published][event]
        rows.append({'Event':event,'Our numerical winner':NAMES.get(ours.variant, ours.variant),
                     'Our JS distance':f'{ours["mean"]:.5f}',
                     'Best paper method':NAMES[published], 'Paper JS distance':f'{paper:.5f}',
                     'Distance reduction (paper − ours)':f'{paper-ours["mean"]:+.5f}',
                     'Relative reduction':f'{100*(paper-ours["mean"])/paper:+.1f}%'})
    parts += ['<section><h2>Table 1 — Winners by event type</h2><p>Lowest Jensen–Shannon distance wins. Each row compares against the lowest published distance for that event.</p>',
              '<div class="scroll">',table(rows),'</div><img src="table1_all_methods.png" alt="Table 1: all event-location distances"></section>']

    rows=[]
    for share in sorted(scores.synthetic_share.unique()):
        candidates=scores[scores.synthetic_share==share]
        candidates=candidates.dropna(subset=['accuracy_mean'])
        if candidates.empty:
            continue
        ours=candidates.loc[candidates.accuracy_mean.idxmax()]
        published=[r for r in PAPER_CLASSIFICATION if r[1]==share]
        if not published:
            rows.append({'Synthetic share':f'{share:.0%}', 'Our numerical winner':NAMES.get(ours.variant, ours.variant), 'Our test accuracy':value(ours.accuracy_mean,ours.accuracy_std), 'Best paper method':'Not published for this share'})
            continue
        paper=max(published,key=lambda r:r[3][0])
        rows.append({'Synthetic share':f'{share:.0%}','Our numerical winner':NAMES.get(ours.variant, ours.variant),
                     'Our test accuracy':value(ours.accuracy_mean,ours.accuracy_std),
                     'Best paper method':NAMES[paper[0]],'Paper test accuracy':value(*paper[3]),
                     'Ours − paper (percentage points)':f'{ours.accuracy_mean-paper[3][0]:+.3f}'})
    parts += ['<section><h2>Table 2 — Winners by synthetic-data share</h2><p>Highest real-test accuracy wins. Train accuracy is displayed in the figure but does not determine the winner.</p>',
              '<div class="scroll">',table(rows),'</div><img src="table2_all_methods.png" alt="Table 2: all train and test accuracies"></section>']

    rows=[]
    for share in sorted(confusion.synthetic_share.unique()):
        for actual,label in enumerate(['DnTouch','NoTouch','UpTouch']):
            candidates=confusion[(confusion.synthetic_share==share)&(confusion.actual==actual)&(confusion.predicted==actual)]
            candidates=candidates.dropna(subset=['mean'])
            if candidates.empty:
                continue
            ours=candidates.loc[candidates['mean'].idxmax()]
            published=[r for r in PAPER_CLASSIFICATION if r[1]==share]
            if not published:
                rows.append({'Synthetic share':f'{share:.0%}', 'Actual class':label, 'Our recall winner':NAMES.get(ours.variant, ours.variant), 'Our recall':value(ours['mean'],ours['std']), 'Best paper method':'Not published for this share'})
                continue
            paper=max(published,key=lambda r:r[4][actual*3+actual][0])
            mean,std=paper[4][actual*3+actual]
            rows.append({'Synthetic share':f'{share:.0%}','Actual class':label,
                     'Our recall winner':NAMES.get(ours.variant, ours.variant),'Our recall':value(ours['mean'],ours['std']),
                         'Best paper method':NAMES[paper[0]],'Paper recall':value(mean,std),
                         'Ours − paper (percentage points)':f'{ours["mean"]-mean:+.3f}'})
    parts += ['<section><h2>Table 3 — Winners by class recall and synthetic-data share</h2><p>Highest diagonal entry (class recall) wins for each class and share. Different rows may select different models; these rows are not a combined confusion matrix. Off-diagonal cells show errors and are included in the full figure.</p>',
              '<div class="scroll">',table(rows),'</div><img src="table3_all_methods.png" alt="Table 3: all full confusion matrices"></section>']
    parts += ['</main></body></html>']
    path=OUT/'index.html'
    path.write_text('\n'.join(parts),encoding='utf-8')
    return path

