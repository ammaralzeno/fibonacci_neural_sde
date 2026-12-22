"""Saved-table exports preserve units, partial protocols and full confusion cells."""
from io import StringIO
import json

import pandas as pd
import pytest

from experiments.neural_SDE.end_to_end.config import configuration
from experiments.neural_SDE.end_to_end.table_visualizations import render_table_visualizations


@pytest.mark.parametrize('horizon,shares', [(100, [0, .25, .5, .75, 1]), (32, [0, .33, 1])])
def test_table_gallery_from_partial_run(tmp_path, horizon, shares):
    cfg = configuration(smoke=True)
    (tmp_path / 'manifest.json').write_text(json.dumps({'configuration': cfg}), encoding='utf-8')
    pd.DataFrame([
        dict(variant=v, horizon=horizon, event=e, mean=mean, std=float('nan'))
        for v, mean in [('baseline', .08), ('adaptive_entropy', .04)]
        for e in ['Bounce', 'Break', 'Hover']
    ]).to_csv(tmp_path / 'table1_fibonacci_js_summary.csv', index=False)
    scores, cells = [], []
    for share in shares:
        for variant, accuracy in ([('real_only', 62)] if share == 0 else [('baseline', 61), ('adaptive_entropy', 62)]):
            scores.append(dict(variant=variant, synthetic_share=share, train_accuracy_mean=63,
                               train_accuracy_std=float('nan'), accuracy_mean=accuracy, accuracy_std=float('nan')))
            for a in range(3):
                for p in range(3):
                    cells.append(dict(variant=variant, synthetic_share=share, actual=a, predicted=p,
                                      mean=60 if a == p else 20, std=float('nan')))
    pd.DataFrame(scores).to_csv(tmp_path / 'table2_classification.csv', index=False)
    pd.DataFrame(cells).to_csv(tmp_path / 'table3_confusion.csv', index=False)
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.csv')}
    page = render_table_visualizations(tmp_path)
    html = page.read_text(encoding='utf-8')
    tables = pd.read_html(StringIO(html))
    assert [len(t) for t in tables] == [3, len(shares), 3 * len(shares)]
    assert html.count('<img ') == 3
    assert 'Different protocol' in html and 'Training budget: 60;' in html
    assert 'conclusion' not in html.lower()
    assert 'one run' in html
    if horizon == 100:
        assert set(tables[0]['Our numerical winner']) == {'Adaptive entropy'}
        assert tables[0]['Distance reduction (paper − ours)'].tolist() == [0, .09, .07]
        # Accuracy is already a percentage: the margin is 0.13 pp, not 13 pp.
        assert tables[1].iloc[1]['Ours − paper (percentage points)'] == pytest.approx(.13)
    else:
        assert tables[0]['Our numerical winner'].eq('Not available at 100 steps').all()
        assert 'Not published for this share' in html
    out = page.parent
    assert all((out / f'table{i}_all_methods.png').stat().st_size > 1000 for i in range(1, 4))
    assert (out / 'tables_1_2_3_all_methods.pdf').read_bytes().startswith(b'%PDF')
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob('*.csv')}
    # The matched paper tables can be rendered inside another run without
    # reading that run's larger-data results or modifying the source results.
    exported = render_table_visualizations(tmp_path, output_root=tmp_path / 'full_data_run')
    assert exported.parent.parent == tmp_path / 'full_data_run'
    assert exported.read_text(encoding='utf-8') == html
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob('*.csv')}
