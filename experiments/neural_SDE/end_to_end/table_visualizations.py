"""Plot saved Tables 1-3 only. Does not train models or alter run artifacts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .artifacts import read_csv
from .table_gallery import NAMES as names
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from experiments.neural_SDE.end_to_end.paper_comparison import PAPER_JS, PAPER_CLASSIFICATION

def heatmap(ax, data, labels, columns, texts, cmap, vmin, vmax, split):
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(columns)), columns, fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x',length=0,pad=10)
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.set_xticks(np.arange(-.5,len(columns),1), minor=True)
    ax.set_yticks(np.arange(-.5,len(labels),1), minor=True)
    ax.grid(which='minor',color='white',linewidth=1)
    ax.tick_params(which='minor',bottom=False,left=False)
    for i,row in enumerate(texts):
        for j,s in enumerate(row):
            rgba=im.cmap(im.norm(data[i,j])); lum=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
            ax.text(j,i,s,ha='center',va='center',fontsize=9,color='white' if lum<.48 else '#14202b')
    ax.axhline(split-.5,color='#152d45',linewidth=3)
    for s in ax.spines.values(): s.set_visible(False)
    return im

def title(fig, main, sub):
    fig.text(.025,.975,main,fontsize=21,weight='bold',va='top',color='#152d45')
    fig.text(.025,.94,sub,fontsize=11,va='top',color='#435469')

def fmt(m,s):
    if pd.isna(m):
        return 'N/A'
    return f'{m:.2f} ± {s:.2f}' if pd.notna(s) else f'{m:.3f}'

def render_table_visualizations(root, output_root=None):
    """Render saved summary tables for any run; never fits or selects a model."""
    ROOT = Path(root)
    OUT = Path(output_root if output_root is not None else ROOT) / "table_visualizations"
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["configuration"]
    order = list(cfg["variants"])
    summary = read_csv(ROOT, "table1_fibonacci_js_summary.csv")
    horizon = 100 if 100 in summary.horizon.values else int(summary.horizon.min())
    protocol = "Paper-comparable protocol requested" if cfg.get("protocol") == "paper_comparable" else "Different protocol: descriptive comparison only"
    foot = (f'{protocol}. Our training budget: {cfg["classifier_samples"]:,}; classifier seeds: {len(cfg["classifier_seeds"])}; generator seeds: {len(cfg["generator_seeds"])}.\n'
            'Paper: 60,000 examples; 10 classifier repeats; 100-step event diagnostics. Original identities/seeds and validation split unspecified.\n'
            'Winners are selected per metric after evaluation; differences are descriptive, not significance claims. One-run results have no standard deviation.')
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":11, "savefig.facecolor":"white"}):
        figs=[]
        j=read_csv(ROOT, 'table1_fibonacci_js_summary.csv')
        labels=[];values=[]
        for model in PAPER_JS:
            labels.append('Paper | '+names[model]);values.append([PAPER_JS[model][e] for e in ['Bounce','Break','Hover']])
        current = j[j.horizon == horizon].pivot(index="variant", columns="event", values="mean")
        for model in [m for m in order+['Vasicek'] if m in current.index]:
            labels.append('Ours | '+names.get(model, model))
            values.append(current.loc[model].reindex(['Bounce','Break','Hover']).tolist())
        fig,ax=plt.subplots(figsize=(14,9));fig.subplots_adjust(left=.41,right=.88,top=.83,bottom=.17)
        title(fig,'Table 1 | Fibonacci event-location distributions',f'Our horizon: {horizon} steps; paper: 100 steps. Lower is better; 0 means identical histograms.')
        js_max = max(.45, float(np.nanmax(values)))
        im=heatmap(ax,np.array(values),labels,['Bounce','Break','Hover'],[[f'{v:.3f}' if pd.notna(v) else 'N/A' for v in row] for row in values],'YlOrRd',0,js_max,3)
        fig.colorbar(im,ax=ax,fraction=.035,pad=.04,label='JS distance')
        fig.text(.025,.12,'Compares where detected events occur across Fibonacci levels, not their frequency or gate semantics.',fontsize=10)
        fig.text(.025,.075,foot,fontsize=9,va='top');figs.append(('table1_all_methods',fig))

        t=read_csv(ROOT, 'table2_classification.csv'); f=read_csv(ROOT, 'table3_confusion.csv')
        rows=[]
        for model,share,tr,te,cells in PAPER_CLASSIFICATION:
            rows.append(('Paper | '+names[model]+f' | {share:.0%}',tr,te,cells))
        for model in [m for m in ['real_only']+order if m in t.variant.unique()]:
            for row in t[t.variant==model].sort_values('synthetic_share').itertuples():
                c=f[(f.variant==model)&(f.synthetic_share==row.synthetic_share)].sort_values(['actual','predicted'])
                assert len(c)==9
                rows.append(('Ours | '+names.get(model, model)+f' | {row.synthetic_share:.0%}',
                            (row.train_accuracy_mean,row.train_accuracy_std),(row.accuracy_mean,row.accuracy_std),list(zip(c['mean'],c['std']))))
        assert rows
        fig,ax=plt.subplots(figsize=(15,max(11,len(rows)*.46+2.4)));fig.subplots_adjust(left=.44,right=.88,top=.90,bottom=.10)
        title(fig,'Table 2 | Classification on real test data',f'All methods and shares. Synthetic share is shown in labels; our training budget: {cfg["classifier_samples"]:,} (paper: 60,000).')
        values=np.array([[r[1][0],r[2][0]] for r in rows]);texts=[[fmt(*r[1]),fmt(*r[2])] for r in rows]
        accuracy_min = min(60, float(np.floor(np.nanmin(values))))
        accuracy_max = max(63, float(np.ceil(np.nanmax(values))))
        im=heatmap(ax,values,[r[0] for r in rows],['Train accuracy (%)','Test accuracy (%)'],texts,'YlGnBu',accuracy_min,accuracy_max,7)
        fig.colorbar(im,ax=ax,fraction=.035,pad=.04,label='Accuracy (%) - higher is better')
        fig.text(.025,.075,'Cells: mean ± standard deviation across classifier repeats. All test examples are real.',fontsize=10)
        fig.text(.025,.05,foot,fontsize=9,va='top');figs.append(('table2_all_methods',fig))

        fig,ax=plt.subplots(figsize=(23,max(11,len(rows)*.46+2.4)));fig.subplots_adjust(left=.24,right=.95,top=.88,bottom=.10)
        title(fig,'Table 3 | Full normalized confusion matrices','All methods and shares. Each group of three columns is one actual class; columns within the group are predicted classes.')
        values=np.array([[c[0] for c in r[3]] for r in rows]);texts=[[fmt(*c) for c in r[3]] for r in rows]
        cols=['DnTouch','NoTouch','UpTouch']*3
        im=heatmap(ax,values,[r[0] for r in rows],cols,texts,'Blues',0,100,7)
        for x,label in zip([1,4,7],['Actual DnTouch','Actual NoTouch','Actual UpTouch']):
            ax.text(x,1.055,label,transform=ax.get_xaxis_transform(),ha='center',fontsize=14,weight='bold',color='#152d45')
        for x in [2.5,5.5]:ax.axvline(x,color='#152d45',linewidth=2)
        for i in range(len(rows)):
            for k in [0,4,8]:
                ax.add_patch(plt.Rectangle((k-.5,i-.5),1,1,fill=False,edgecolor='#15a088',linewidth=1.4))
        fig.text(.025,.075,'Cells: mean ± standard deviation (%). Each actual-class group sums to about 100%; green outlines mark correct predictions.',fontsize=11)
        fig.text(.025,.05,foot,fontsize=10,va='top');figs.append(('table3_all_methods',fig))

        with PdfPages(OUT/'tables_1_2_3_all_methods.pdf') as pdf:
            for name,fig in figs:
                fig.savefig(OUT/f'{name}.png',dpi=160)
                pdf.savefig(fig)
                plt.close(fig)
    from .table_gallery import build
    return build(ROOT, output_root=output_root)
