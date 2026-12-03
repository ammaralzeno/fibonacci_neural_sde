"""Compact reports preserve scientific measurements and rebuild from the archive."""
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from experiments.neural_SDE.end_to_end.artifacts import consolidate_csvs, read_csv, csv_chunks
from experiments.neural_SDE.end_to_end.config import configuration
from experiments.neural_SDE.end_to_end.measurements import measure_path, build_tables
from experiments.neural_SDE.end_to_end.report import render


def test_archive_roundtrip_updates_and_identifier_types(tmp_path):
    path = tmp_path / 'nested'
    path.mkdir()
    data = b'issue_id,value\n00123001,2\n26448501C,3\n'
    (path / 'data.csv').write_bytes(data)
    model = tmp_path / 'best.ckpt'
    model.write_bytes(b'model')
    archive = consolidate_csvs(tmp_path)
    assert not list(tmp_path.rglob('*.csv'))
    with zipfile.ZipFile(archive) as z:
        assert z.read('nested/data.csv') == data and z.testzip() is None
    assert read_csv(tmp_path, 'nested/data.csv', dtype={'issue_id': str}).issue_id.tolist() == ['00123001', '26448501C']
    assert sum(len(c) for c in csv_chunks(tmp_path, 'nested/data.csv')) == 2
    (tmp_path / 'new.csv').write_text('x\n4\n')
    consolidate_csvs(tmp_path)
    with zipfile.ZipFile(archive) as z:
        assert z.read('nested/data.csv') == data and 'new.csv' in z.namelist()
    assert model.read_bytes() == b'model'
    with pytest.raises(ValueError):
        read_csv(tmp_path, '../outside.csv')


def test_compact_dashboard_rebuilds_without_loose_csvs(tmp_path):
    cfg = configuration(smoke=True)
    (tmp_path / 'manifest.json').write_text(json.dumps({'status':'complete', 'configuration':cfg}))
    paths, gates, events, runs, cells, coverage = [], [], [], [], [], []
    for variant in cfg['variants']:
        folder = tmp_path / variant / 'seed_1'
        folder.mkdir(parents=True)
        pd.DataFrame([{'epoch':0}]).to_csv(folder / 'loss_history.csv', index=False)
        for iid in ['00123001', '26448501C']:
            for source in ['real', 'synthetic']:
                identity = dict(variant=variant, generator_seed=1, horizon=32, issue_id=iid,
                                origin_date='2018-01-02', source=source, path_id=0, diagnostic_origin=True)
                future = np.linspace(2, 2.1, 33)
                row, _, _, gs, _ = measure_path(future, np.linspace(1, 2, 252), identity, np.full((33,3),1/3))
                paths.append(row)
                gates.extend(gs)
                events.append(dict(identity, event='Bounce', level=1))
        (folder / 'test_paths').mkdir()
        for ordinal in range(2):
            np.savez_compressed(folder / 'test_paths' / f'h32_origin_{ordinal:05d}.npz',
                                prices=np.full((2,33),2.), gates=np.tile([.2,.3,.5],(2,33,1)))
        coverage.append(dict(variant=variant, horizon=32, attempted=2, positive_finite=2, sanity_valid=2))
        for share in cfg['synthetic_shares']:
            if share == 0 and variant != 'baseline':
                continue
            name = variant if share else 'real_only'
            runs.append(dict(variant=name, synthetic_share=share, generator_seed=1, classifier_seed=1,
                             train_accuracy=.6, accuracy=.6, balanced_accuracy=.6, macro_f1=.6))
            for a in range(3):
                for p in range(3):
                    cells.append(dict(variant=name, synthetic_share=share, actual=a, predicted=p, percent=60 if a==p else 20))
    for name, rows in [('path_metrics',paths),('gate_steps',gates),('events',events),
                       ('classifier_runs',runs),('classifier_confusions',cells),('coverage',coverage)]:
        pd.DataFrame(rows).to_csv(tmp_path / (name+'.csv'),index=False)
    pd.DataFrame([dict(split='test',horizon=32,table1_origin=True)]*2).to_csv(tmp_path/'generation_cohort.csv',index=False)
    build_tables(tmp_path,cfg)
    original = {p.relative_to(tmp_path).as_posix():p.read_bytes() for p in tmp_path.rglob('*.csv')}
    index = render(tmp_path)
    page = index.read_text(encoding='utf-8')
    assert index.name == 'index.html' and len(page) < 150000
    assert 'base64' not in page and page.count('<img ') == 8
    assert 'Expert utilization' in page and 'Table 3' in page and 'Paired statistical tests' in page
    assert len(list((tmp_path/'figures').glob('*.png'))) == 5
    assert not list(tmp_path.rglob('*.csv'))
    assert (tmp_path/'report.html').stat().st_size < 300
    with zipfile.ZipFile(tmp_path/'measurements.zip') as z:
        assert {key:z.read(key) for key in original} == original
    # Recompute statistics from archived inputs, then render and repack the new summaries.
    # Older completed runs predate the explicit diagnostic-origin flag.
    pd.DataFrame([dict(split='test',horizon=32)]*2).to_csv(tmp_path/'generation_cohort.csv',index=False)
    reference = tmp_path.with_name(tmp_path.name + '_paper_reference')
    reference.mkdir()
    paper_cfg = configuration(profile='paper')
    (reference/'manifest.json').write_text(json.dumps(dict(status='complete', configuration=paper_cfg,
        prepared_counts=dict(generator_stocks=50, classifier_test_stocks=500, table1_origins=500, financial_origins=10000))))
    for name in ['table1_fibonacci_js_summary', 'table2_classification', 'table3_confusion']:
        data = read_csv(tmp_path, name+'.csv')
        if name == 'table1_fibonacci_js_summary':
            data['horizon'] = 100
        elif name == 'table2_classification':
            data['accuracy_mean'] = 80
        data.to_csv(reference/(name+'.csv'), index=False)
    source_before = {p.name:p.read_bytes() for p in reference.iterdir()}
    (tmp_path/'manifest.json').write_text(json.dumps(dict(status='complete',configuration=cfg,
        report_settings={'paper_reference_run':str(reference)})))
    build_tables(tmp_path,cfg)
    render(tmp_path)
    assert not list(tmp_path.rglob('*.csv'))
    assert read_csv(tmp_path,'table2_classification.csv').accuracy_mean.eq(60).all()
    page = (tmp_path/'index.html').read_text(encoding='utf-8')
    assert 'Separate benchmarks' in page and '80.00%' in page
    assert '2 stocks, 60 classifier training examples' in page
    assert 'Paper comparison settings (Tables 1-3 only)' in page
    assert json.loads((tmp_path/'manifest.json').read_text())['configuration']['paper_reference_run'] is None
    assert source_before == {p.name:p.read_bytes() for p in reference.iterdir()}
    assert json.loads((tmp_path/'table_visualizations/source.json').read_text())['paper_tables_run'] == str(reference)
