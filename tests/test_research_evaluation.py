"""Evaluation of generated paths, on data where the right answer is known."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.research.config import ExperimentConfig, Periods
from experiments.research.data import make_panel, other_windows, test_origins as origins_of
from experiments.research.evaluation import METRICS, REAL, autocorrelations, compare, evaluate
from experiments.research.generators import Rollout

SD = 0.02
CFG = ExperimentConfig("check", ("A", "B"), ("gbm_train", "vasicek"),
                       Periods("2010-01-01", "2014-12-31", "2015-12-31", "2017-12-31"), seeds=(1, 2), n_paths=200)


def walk(rng, sd, shape):
    steps = rng.normal(0, sd, shape)
    steps[:, 0] = 0
    return 50 * np.exp(steps.cumsum(1))


@pytest.fixture(scope="module")
def run():
    """Real prices are a random walk. gbm_train has the same law; vasicek stands for a model that is too volatile."""
    rng, dates = np.random.default_rng(0), pd.bdate_range("2010-01-01", "2017-12-31")
    prices = walk(rng, SD, (2, len(dates)))
    panel = make_panel(pd.concat([pd.DataFrame(dict(IssueId=a, Date=dates, ClAdjLoc=p)) for a, p in zip("AB", prices)]),
                       CFG.universe, CFG.periods.start, CFG.periods.test_end)
    origins = origins_of(panel, CFG)
    paths = {(name, seed, o.date): walk(rng, sd, (200, 253, 2)) for o in origins for seed in CFG.seeds
             for name, sd in (("gbm_train", SD), ("vasicek", 2 * SD))}
    paths["vasicek", 1, origins[0].date][:50, 7, 0] = -1  # a quarter of the paths of asset A are invalid
    return SimpleNamespace(cfg=CFG, panel=panel, origins=origins,
                           load=lambda name, seed, origin: Rollout(paths[name, seed, origin.date]))


@pytest.fixture(scope="module")
def table(run):
    return evaluate(run)


def test_other_windows_do_not_overlap_the_future(run):
    origin = run.origins[1]
    windows = other_windows(run.panel, origin)
    assert windows.shape[1:] == origin.future.shape and len(windows) == (len(run.panel.dates) - 1) // 252 - 1
    inside = set(origin.future[1:-1, 0])
    assert not any(inside & set(window[:, 0]) for window in windows)


def test_table_has_every_comparison_once(run, table):
    keys = ["generator", "seed", "origin", "asset", "metric"]
    assert not table.duplicated(keys).any()
    sources = 1 + len(CFG.generators) * len(CFG.seeds)
    assert len(table) == sources * len(run.origins) * 2 * (len(METRICS) + 1)
    assert table.error.notna().all()


def test_errors_identify_the_right_model(table):
    errors = table.groupby(["metric", "generator"]).error.mean().unstack()
    for metric in ("std", "wasserstein"):
        assert errors.vasicek[metric] > 5 * errors.gbm_train[metric]
        assert errors.gbm_train[metric] < 2 * errors[REAL][metric]
    assert table[(table.generator == "gbm_train") & (table.metric == "std")].value.mean() == pytest.approx(SD, rel=.02)


def test_invalid_paths_are_counted_and_left_out(table):
    share = table[table.metric == "invalid_share"].set_index(["generator", "seed", "origin", "asset"]).value
    assert share.max() == 0.25 and (share > 0).sum() == 1
    row = table[(table.metric == "std") & (table.paths == 150)]
    assert len(row) == 1 and row.value.item() == pytest.approx(2 * SD, rel=.05)


def test_autocorrelation_error_matches_the_curves(run, table):
    curves = autocorrelations(run)
    keys = ["generator", "seed", "origin", "asset"]
    part = curves[curves.series == "absolute"]
    error = ((part.value - part.real) ** 2).groupby([part[k] for k in keys]).mean() ** 0.5
    expected = table[table.metric == "acf_absolute"].set_index(keys).error
    pd.testing.assert_series_equal(error.sort_index(), expected.sort_index(), check_names=False)


def test_comparison_is_paired_by_asset(table):
    result = compare(table, "gbm_train").set_index("metric")
    assert set(result.index) == set(METRICS) and (result.generator == "vasicek").all() and (result.assets == 2).all()
    assert result.low["std"] > 0 and result.p["std"] > 0.3  # two assets can never give a small p-value
    assert (result.p_holm >= result.p).all()
    without = table.assign(error=table.error.where(table.generator != "vasicek"))
    assert compare(without, "gbm_train").empty  # a model without valid paths cannot be compared
    with pytest.raises(ValueError, match="reference"):
        compare(table, "nsde_full")


def test_unknown_metric_is_rejected(run):
    with pytest.raises(ValueError, match="Unknown metrics"):
        evaluate(run, ["sharpness"])
