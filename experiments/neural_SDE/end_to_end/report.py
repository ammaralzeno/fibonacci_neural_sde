"""Compact dashboard from saved measurements; no fitting or model changes."""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .artifacts import read_csv, csv_chunks, consolidate_csvs
from .table_gallery import NAMES
from experiments.neural_SDE.gating_diagnostics.statistics import PROBS

COLORS = ['#0072B2', '#D55E00', '#009E73']
EVENTS = ['Bounce', 'Break', 'Hover']
KEYS = ['variant', 'generator_seed', 'horizon', 'issue_id', 'origin_date', 'source']


def read(root, name):
    """Stock identifiers remain strings, including leading zeros."""
    try:
        if name == 'path_metrics':
            parts = []
            for chunk in csv_chunks(root, name + '.csv', dtype={'issue_id': str}):
                if 'diagnostic_origin' in chunk:
                    chunk = chunk[chunk.diagnostic_origin]
                parts.append(chunk)
            return pd.concat(parts, ignore_index=True)
        return read_csv(root, name + '.csv', dtype={'issue_id': str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def render(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    cfg = dict(manifest['configuration'])
    # Presentation settings do not rewrite the configuration used for training.
    cfg.update(manifest.get('report_settings', {}))
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    h = min(cfg['horizons'])
    quality = read(root, 'quality_summary')
    keep = [*KEYS, 'diagnostic_origin', 'positive_finite', *PROBS, *[p + '_winner_share' for p in PROBS]]
    parts = []
    for chunk in csv_chunks(root, 'path_metrics.csv', dtype={'issue_id': str}, usecols=lambda c: c in keep):
        if 'diagnostic_origin' in chunk:
            chunk = chunk[chunk.diagnostic_origin]
        parts.append(chunk)
    paths = pd.concat(parts, ignore_index=True)
    sections = []

    def save(fig, name, heading, caption):
        fig.tight_layout()
        fig.savefig(out / (name + '.png'), dpi=135, bbox_inches='tight')
        plt.close(fig)
        sections.append(f'<section><h2>{html.escape(heading)}</h2><p class="note">{html.escape(caption)}</p>'
                        f'<img loading="lazy" src="figures/{name}.png" alt="{html.escape(heading)}"></section>')

    # Event frequency and event location are distinct properties.
    valid = paths[(paths.horizon == h) & paths.positive_finite]
    denominator = valid.groupby(KEYS).size().rename('n').reset_index()
    bins = []
    for chunk in csv_chunks(root, 'events.csv', dtype={'issue_id': str}):
        chunk = chunk[chunk.horizon == h]
        if chunk.empty:
            continue
        chunk = chunk.merge(denominator, on=KEYS, how='left', validate='many_to_one')
        if chunk.n.isna().any():
            raise ValueError('Event path is missing from the valid diagnostic cohort')
        chunk['weight'] = 1 / chunk.n
        bins.append(chunk.groupby(['variant', 'source', 'event', 'level']).weight.sum())
    hist = pd.concat(bins).groupby(level=[0, 1, 2, 3]).sum() if bins else pd.Series(dtype=float)
    models = [v for v in [*cfg['variants'], 'Vasicek'] if v in quality.variant.unique()]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for k, event in enumerate(EVENTS):
        q = quality[(quality.horizon == h) & (quality.metric == event + '_per_100')]
        base = q[q.variant == 'baseline']
        labels = ['Real'] + [NAMES.get(v, v) for v in models]
        values = [base.real.iloc[0] if len(base) else np.nan] + [
            q[q.variant == v].synthetic.iloc[0] if len(q[q.variant == v]) else np.nan for v in models]
        axes[0, k].bar(labels, values, color=['#263746'] + ['#0072B2'] * len(models))
        axes[0, k].set(title=event, ylabel='Events per 100 steps')
        axes[0, k].tick_params(axis='x', labelrotation=65)
        for label, variant, source in [('Real', 'baseline', 'real')] + [(NAMES.get(v, v), v, 'synthetic') for v in models]:
            key = (variant, source, event)
            if len(hist) and key in hist.index.droplevel('level'):
                values = hist.loc[key].reindex(range(7), fill_value=0).to_numpy(float)
                if values.sum():
                    axes[1, k].plot(range(7), values / values.sum(), 'o-', label=label)
        axes[1, k].set(xticks=range(7), xticklabels=['0', '.236', '.382', '.5', '.618', '.786', '1'],
                       xlabel='Fixed Fibonacci level', ylabel='Conditional event proportion', ylim=(0, 1))
    if axes[1, 0].lines:
        axes[1, 0].legend(fontsize=7)
    save(fig, 'event_distributions', 'Bounce / Break / Hover distributions',
         f'{h}-step trajectories. Top: stock-averaged event frequencies. Bottom: event locations with Monte Carlo-normalized origin weights, as in Table 1. Hover can precede Bounce or Break. Missing events are not plotted.')

    edges = np.linspace(0, 1, 26)
    gate_hist = {}
    for chunk in csv_chunks(root, 'gate_steps.csv', usecols=['variant', 'source', 'horizon', *PROBS]):
        for (variant, source), group in chunk[chunk.horizon == h].groupby(['variant', 'source']):
            for k, p in enumerate(PROBS):
                key = (variant, source, k)
                gate_hist[key] = gate_hist.get(key, np.zeros(25)) + np.histogram(group[p].dropna(), edges)[0]
    moe = [v for v in cfg['variants'] if (v, 'real', 0) in gate_hist]
    # Synthetic step gates are stored only in NPZs, not duplicated in gate_steps.csv.
    cohort = read(root, 'generation_cohort')
    split = 'statistics' if cfg.get('protocol') == 'paper_comparable' else 'test'
    cohort = cohort[(cohort.split == split) & (cohort.horizon == h)].reset_index(drop=True)
    for variant in moe:
        for seed in cfg['generator_seeds']:
            diagnostic = cohort.get('table1_origin', pd.Series(True, index=cohort.index))
            for ordinal in cohort.index[diagnostic]:
                path = root / variant / f'seed_{seed}' / 'test_paths' / f'h{h}_origin_{ordinal:05d}.npz'
                with np.load(path, allow_pickle=False) as data:
                    prices, gates = data['prices'], data['gates']
                    valid = np.isfinite(prices).all(1) & (prices > 0).all(1) & np.isfinite(gates).all(axis=(1, 2))
                    for k in range(3):
                        key = (variant, 'synthetic', k)
                        gate_hist[key] = gate_hist.get(key, np.zeros(25)) + np.histogram(gates[valid, :, k], edges)[0]
    fig, axes = plt.subplots(max(1, len(moe)), 3, figsize=(14, 2.5 * max(1, len(moe))), squeeze=False)
    for variant, axs in zip(moe, axes):
        for k, ax in enumerate(axs):
            for source, style in [('real', '-'), ('synthetic', '--')]:
                count = gate_hist.get((variant, source, k), np.zeros(25))
                if count.sum():
                    ax.plot((edges[1:] + edges[:-1]) / 2, count / count.sum(), style, color=COLORS[k], label=source)
            ax.set(title=f'{NAMES.get(variant, variant)}: {EVENTS[k]}', xlabel='Gate weight', ylabel='Observation proportion', xlim=(0, 1))
            if ax.lines:
                ax.legend(fontsize=7)
    if not moe:
        axes[0, 0].text(.1, .5, 'No mixture-of-experts gates available')
    save(fig, 'gating_distributions', 'Gating distributions',
         f'Real versus synthetic gate weights at {h} steps, pooled over diagnostic observations. These weights are not calibrated event probabilities.')

    try:
        semantic = read(root, 'gate_event_summary')
    except (FileNotFoundError, KeyError):
        semantic = pd.DataFrame()
    if not semantic.empty:
        semantic['variant'] = semantic.variant.map(lambda name: NAMES.get(name, name))
        sections.append(
            '<section><h2>Gate weights before Fibonacci outcomes</h2><p class="note">'
            'The gate is read one step before a confirmed Bounce or Break exit, or one step before Hover onset. '
            'Matching gate lift compares the corresponding weight with its mean before the other two outcomes '
            'within the same stock and seed. Hover can overlap Bounce or Break within an interaction. '
            'Intervals resample stocks and missing comparisons have insufficient outcome coverage.</p>'
            '<details><summary>Outcome counts, weights and matching gate lift</summary><div class="scroll">'
            + semantic.to_html(index=False, float_format=lambda x: f'{x:.4f}', na_rep='Unavailable')
            + '</div></details></section>'
        )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    g = paths[(paths.horizon == h) & paths.variant.isin(moe)]
    means = g.groupby(KEYS)[list(PROBS) + [p + '_winner_share' for p in PROBS]].mean().reset_index()
    for group in [['variant', 'source', 'generator_seed', 'issue_id'], ['variant', 'source', 'generator_seed'], ['variant', 'source']]:
        means = means.groupby(group).mean(numeric_only=True).reset_index()
    for ax, suffix, title in zip(axes, ['', '_winner_share'], ['Average soft gate weights', 'Argmax expert selections']):
        labels = [NAMES.get(r.variant, r.variant) + ': ' + r.source for r in means.itertuples()]
        bottom = np.zeros(len(means))
        for k, p in enumerate(PROBS):
            values = means[p + suffix].to_numpy()
            ax.bar(labels, values, bottom=bottom, color=COLORS[k], label=EVENTS[k])
            bottom += values
        ax.tick_params(axis='x', labelrotation=65)
        ax.set(title=title, ylabel='Share', ylim=(0, 1.03))
        ax.legend(fontsize=8)
    save(fig, 'expert_utilization', 'Expert utilization',
         'Origins are averaged within stocks, then stocks and generator seeds receive equal weight. Read argmax shares together with soft weights and the low-margin rate in the archived quality summary.')

    single_horizon = len(cfg['horizons']) == 1
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, metric in zip(axes.flat, ['mean_return', 'return_volatility', 'maximum_drawdown', 'terminal_return', 'abs_return_acf1']):
        groups = list(quality[quality.metric == metric].groupby('variant'))
        for i, (variant, group) in enumerate(groups):
            group = group.sort_values('horizon')
            errors = np.maximum(0, np.array([group.absolute_error - group.low, group.high - group.absolute_error]))
            if single_horizon:
                ax.errorbar(group.absolute_error, [i], xerr=errors, marker='o')
            else:
                ax.errorbar(group.horizon, group.absolute_error, yerr=errors, marker='o', label=NAMES.get(variant, variant))
        ax.set(title=metric.replace('_', ' '))
        if single_horizon:
            ax.set(yticks=range(len(groups)), yticklabels=[NAMES.get(v, v) for v, _ in groups], xlabel='Stock-averaged absolute error')
            ax.tick_params(axis='y', labelsize=8)
        else:
            ax.set(xlabel='Forecast horizon (steps)', ylabel='Stock-averaged absolute error')
    coverage = read(root, 'coverage')
    coverage_groups = list(coverage.groupby('variant'))
    for i, (variant, group) in enumerate(coverage_groups):
        total = group.groupby('horizon')[['attempted', 'positive_finite', 'sanity_valid']].sum()
        if single_horizon:
            axes.flat[-1].barh(i, (total.sanity_valid / total.attempted).iloc[0])
        else:
            axes.flat[-1].plot(total.index, total.sanity_valid / total.attempted, 'o-', label=NAMES.get(variant, variant))
    axes.flat[-1].set(title='Sanity-valid trajectory share')
    if single_horizon:
        axes.flat[-1].set(yticks=range(len(coverage_groups)), yticklabels=[NAMES.get(v, v) for v, _ in coverage_groups], xlabel='Share', xlim=(0, 1.03))
        axes.flat[-1].tick_params(axis='y', labelsize=8)
    else:
        axes.flat[-1].set(xlabel='Forecast horizon (steps)', ylabel='Share', ylim=(0, 1.03))
    if not single_horizon and axes.flat[0].lines:
        axes.flat[0].legend(fontsize=7)
    save(fig, 'trajectory_statistics', 'Long-term trajectory statistics',
         f'Available horizons: {sorted(cfg["horizons"])}. Errors compare generated ensemble means with matched real futures; intervals resample stocks conditional on fitted models. Financial errors use positive finite paths; sanity-valid coverage is separate. A 100-step-only run provides no 252/504-step evidence.')

    scores = read(root, 'table2_classification')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for variant, group in scores.groupby('variant'):
        group = group.sort_values('synthetic_share')
        for ax, metric in zip(axes, ['accuracy', 'macro_f1']):
            ax.errorbar(group.synthetic_share * 100, group[metric + '_mean'], yerr=group[metric + '_std'].fillna(0), marker='o', label=NAMES.get(variant, variant))
            ax.set(xlabel='Synthetic training share (%)', ylabel=metric.replace('_', ' ') + ' (%)')
    axes[0].legend(fontsize=8)
    save(fig, 'downstream_classification', 'Downstream classification performance',
         'All methods use the same real test examples and unchanged classifier. Error bars show training-repeat standard deviations, not test-population confidence intervals.')

    from .table_visualizations import render_table_visualizations
    from .paper_comparison import financial_comparison, paper_reference
    reference = paper_reference(cfg)
    gallery = render_table_visualizations(reference or root, output_root=root)
    document = gallery.read_text(encoding='utf-8')
    document = document.replace('src="table', 'loading="lazy" src="table_visualizations/table')
    document = document.replace('href="tables_1_2_3_all_methods.pdf"', 'href="table_visualizations/tables_1_2_3_all_methods.pdf"')
    document = document.replace('<h1>Tables 1-3: all methods versus the original paper</h1>', '<h1>Experiment 5: synthetic data and gating</h1>')
    if reference:
        note = (f'<p class="note"><strong>Separate benchmarks:</strong> The five diagnostic plots and paired tests use this completed Experiment 5 run: '
                f'{cfg["num_stocks"]} stocks, {cfg["classifier_samples"]:,} classifier training examples, '
                f'{len(cfg["generator_seeds"])} generator seeds, {len(cfg["classifier_seeds"])} classifier repeats, '
                f'and horizons {html.escape(str(sorted(cfg["horizons"])))}. '
                'Tables 1-3 below use the separate completed paper-matched benchmark: 50 generator stocks, 500 test stocks, 60,000 training samples, '
                '100-step diagnostics and 10 classifier repeats. Results from the two experiments are kept separate. '
                f'Paper-table source: {html.escape(str(reference))}.</p>')
        document = document.replace('<h1>Experiment 5: synthetic data and gating</h1>', '<h1>Experiment 5: synthetic data and gating</h1>' + note)
        document = document.replace('Paper-comparable budgets requested.', 'Paper comparison settings (Tables 1-3 only).')
        (root / 'table_visualizations' / 'source.json').write_text(json.dumps({'diagnostics_run':str(root.resolve()), 'paper_tables_run':str(reference)}, indent=2), encoding='utf-8')
    document = document.replace('<section><h2>Table 1', ''.join(sections) + '<section><h2>Table 1', 1)
    financial = financial_comparison(root)
    if not financial.empty:
        financial['variant'] = financial.variant.map(lambda name: NAMES.get(name, name))
        document = document.replace(
            '</main>',
            '<section><h2>Financial statistics versus the paper</h2><p class="note">'
            'The paper reports absolute differences between cross-stock means for 100-step trajectories. '
            'These percentage-point gaps differ from the per-origin errors in the trajectory plot. '
            'See the run protocol before comparing across cohorts and periods.</p>'
            '<details><summary>Mean return, daily volatility and maximum drawdown</summary><div class="scroll">'
            + financial.to_html(index=False, float_format=lambda x: f'{x:.4f}', na_rep='Unavailable')
            + '</div></details></section></main>'
        )
    details = []
    for name in ['paired_classifier_tests', 'paired_quality_tests']:
        tests = read(root, name)
        if len(tests):
            cols = [c for c in ['variant', 'compared_to', 'synthetic_share', 'horizon', 'metric', 'stocks',
                                'repeats', 'accuracy_gain', 'baseline_minus_variant_error',
                                'low', 'high', 'p_holm'] if c in tests]
            details.append(f'<details><summary>{name.replace("_", " ").title()}</summary><div class="scroll">' + tests[cols].to_html(index=False, float_format=lambda x: f'{x:.5g}') + '</div></details>')
    document = document.replace('</main>', '<section><h2>Paired statistical tests</h2><p class="note">Accuracy gains are fractions (multiply by 100 for percentage points). Positive error reductions favour the variant. p_holm adjusts for multiple comparisons.</p>' + ''.join(details) + '</section></main>')
    (root / 'index.html').write_text(document, encoding='utf-8')
    (root / 'report.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=index.html"><a href="index.html">Open compact dashboard</a>', encoding='utf-8')
    gallery.write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../index.html"><a href="../index.html">Open compact dashboard</a>', encoding='utf-8')
    consolidate_csvs(root)
    legacy = ['training', 'gate_semantics', 'direction_contributions', 'financial_quality', 'stock_distributions',
              'fibonacci_events', 'coverage', 'temporal', 'transitions_dwells', 'classification', 'confusion', 'paired_examples']
    for name in legacy:
        path = out / (name + '.png')
        if path.is_file() and not path.is_symlink():
            path.resolve().relative_to(root.resolve())
            path.unlink()
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest.update(report='index.html', measurements='measurements.zip', output_layout='compact')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return root / 'index.html'
