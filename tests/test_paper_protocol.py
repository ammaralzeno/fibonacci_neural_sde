"""Paper budgets, expanded cohorts, independent validation, and complete comparison tables."""
import json

import numpy as np
import pandas as pd

from experiments.neural_SDE.end_to_end.config import configuration
from experiments.neural_SDE.end_to_end.data import load_input, select_cohorts, origins, sde_dataset
from experiments.neural_SDE.end_to_end.pipeline import run
from experiments.neural_SDE.end_to_end.paper_comparison import PAPER_CLASSIFICATION, PAPER_JS, export_comparison
from experiments.neural_SDE.end_to_end.paper_comparison import paper_reference
import pytest


def test_reference_requires_completed_size_matched_paper_run(tmp_path):
    assert paper_reference({}) is None
    cfg = configuration(profile='paper')
    manifest = dict(status='complete', configuration=cfg,
                    prepared_counts=dict(generator_stocks=50, classifier_test_stocks=500,
                                         table1_origins=500, financial_origins=10000))
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert paper_reference({'paper_reference_run':str(tmp_path)}) == tmp_path
    manifest['configuration']['cohort_scope'] = 'all'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='matched run'):
        paper_reference({'paper_reference_run':str(tmp_path)})
    manifest['configuration']['cohort_scope'] = 'sample'
    manifest['status'] = 'prepared'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='matched run'):
        paper_reference({'paper_reference_run':str(tmp_path)})


def fixture_prices():
    dates = pd.bdate_range("2014-12-31", "2020-12-31")
    frames = []
    for i in range(6):
        p = 40 * np.exp(np.cumsum(np.random.default_rng(i+50).normal(0, .01, len(dates))))
        frames.append(pd.DataFrame(dict(IssueId=f"stock{i}", Date=dates, ClAdjLoc=p)))
    return pd.concat(frames, ignore_index=True)


def test_profiles_preserve_existing_defaults_and_match_published_budgets():
    assert configuration()["classifier_samples"] == 21000
    cfg = configuration(profile="paper")
    assert cfg["classifier_samples"] == 60000 and cfg["classifier_num_stocks"] == 500
    assert cfg["num_stocks"] == 50 and cfg["paths_per_origin"] == 20
    assert cfg["financial_origins_per_stock"] * cfg["num_stocks"] == 10000
    assert cfg["test_origins_per_stock"] * cfg["num_stocks"] == 500
    assert cfg["train_end"] == cfg["validation_end"] == "2017-12-31"
    assert len(cfg["classifier_seeds"]) == 10
    assert configuration(profile="all")["cohort_scope"] == "all"


def test_generator_and_classifier_cohorts_and_random_split():
    frame = fixture_prices()
    cfg = configuration(dict(num_stocks=2, classifier_num_stocks=6), profile="paper")
    ids = sorted(frame.IssueId.unique())
    c = select_cohorts(frame, ids, cfg)
    assert len(c["generator"]) == 2 and len(c["classifier_test"]) == 6
    assert set(c["generator"]) <= set(c["classifier_train"])
    assert not set(c["classifier_train"]) & set(c["classifier_validation"])
    genframe = frame[frame.IssueId.isin(c["generator"])]
    tr, val, membership = sde_dataset(genframe, c["generator"], cfg)
    assert len(tr) == int(.8 * len(tr.dataset))
    assert not set(tr.indices) & set(val.indices)
    assert len(tr) + len(val) == len(tr.dataset)
    assert membership.target_date.max() <= "2017-12-31"
    assert membership.query("split == 'validation'").target_date.min() < membership.query("split == 'train'").target_date.max()
    cohort = origins(genframe, cfg, "statistics", 100)
    assert len(cohort) == 400
    assert max(o["dates"][-1] for o in cohort) <= "2017-12-31"
    assert all(len(o["future"]) == 101 and len(o["history"]) == 252 for o in cohort)
    assert [o["origin_date"] for o in cohort] == [o["origin_date"] for o in origins(genframe, cfg, "statistics", 100)]


def test_all_profile_reads_every_eligible_stock_from_input(tmp_path):
    frame = fixture_prices()
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    overrides = dict(data_path=str(path), universe_path="does_not_exist", num_stocks=2,
                     classifier_num_stocks=4)
    _, sample, _ = load_input(configuration(overrides, profile="paper"))
    allframe, allids, _ = load_input(configuration(overrides, profile="all"))
    assert len(sample) == 4 and len(allids) == 6
    assert set(allids) == set(frame.IssueId)
    cohorts = select_cohorts(allframe, allids, configuration(overrides, profile="all"))
    assert set(cohorts["generator"]) == set(cohorts["classifier_train"])


def test_preflight_checks_capacity_and_does_not_train(tmp_path):
    path = tmp_path / "prices.csv"
    fixture_prices().to_csv(path, index=False)
    cfg = configuration(dict(data_path=str(path), num_stocks=2, classifier_num_stocks=6,
                             classifier_samples=60, bootstrap_samples=10), profile="paper")
    root = tmp_path / "study"
    manifest_path = run(root, cfg, preflight=True)
    m = json.loads(manifest_path.read_text())
    assert m["status"] == "prepared"
    assert m["prepared_counts"]["financial_origins"] == 400
    assert m["prepared_counts"]["table1_origins"] == 20
    assert m["prepared_counts"]["classifier_test_stocks"] == 6
    assert all(c["real_available"] >= c["required_real_only"] for c in m["classifier_capacity"])
    assert not list(root.rglob("*.ckpt"))
    train = pd.read_csv(root / "classifier_train_cohort.csv")
    validation = pd.read_csv(root / "classifier_validation_cohort.csv")
    test = pd.read_csv(root / "classifier_test_cohort.csv")
    assert not set(train.issue_id) & set(validation.issue_id)
    assert max(train.date.max(), validation.date.max()) <= "2017-12-31"
    assert test.date.min() > "2017-12-31"


def test_paper_comparison_contains_all_published_cells(tmp_path):
    root, output = tmp_path / "run", tmp_path / "comparison"
    root.mkdir()
    cfg = configuration()
    (root / "manifest.json").write_text(json.dumps(dict(status="complete", configuration=cfg)))
    js, scores, cells = [], [], []
    for variant, events in PAPER_JS.items():
        for event, value in events.items():
            js.append(dict(variant=variant, horizon=100, event=event, mean=value, std=.01))
    for variant, share, train, test, cm in PAPER_CLASSIFICATION:
        scores.append(dict(variant=variant, synthetic_share=share, train_accuracy_mean=train[0],
                           train_accuracy_std=train[1], accuracy_mean=test[0], accuracy_std=test[1]))
        for a in range(3):
            for p in range(3):
                mean, std = cm[3*a+p]
                cells.append(dict(variant=variant, synthetic_share=share, actual=a, predicted=p, mean=mean, std=std))
    pd.DataFrame(js).to_csv(root / "table1_fibonacci_js_summary.csv", index=False)
    pd.DataFrame(scores).to_csv(root / "table2_classification.csv", index=False)
    pd.DataFrame(cells).to_csv(root / "table3_confusion.csv", index=False)
    pd.DataFrame([dict(variant="baseline", horizon=100, metric="maximum_drawdown", stocks=50,
                       real=.14, synthetic=.18, absolute_error=.08)]).to_csv(root / "quality_summary.csv", index=False)
    export_comparison(root, output)
    assert len(pd.read_csv(output / "table1_comparison.csv")) == 9
    assert len(pd.read_csv(output / "table2_comparison.csv")) == 7
    assert len(pd.read_csv(output / "table3_comparison.csv")) == 21
    assert pd.read_csv(output / "table2_comparison.csv").test_difference_pp.eq(0).all()
    financial = pd.read_csv(output / "financial_statistics_comparison.csv").iloc[0]
    assert np.isclose(financial.absolute_mean_gap_pp, 4.)
    assert financial.paper_same_method_gap_pp == 4.097
    assert "descriptive" in json.loads((output / "provenance.json").read_text())["comparison_status"]
