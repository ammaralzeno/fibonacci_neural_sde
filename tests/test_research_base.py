"""Rules every generator and every run of the paper experiments must follow."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from experiments.research.config import ExperimentConfig, Periods
from experiments.research.data import make_panel, split, test_origins as origins_of
from experiments.research.generators import GENERATORS, build
from experiments.research.runs import Run

PERIODS = Periods("2015-01-01", "2016-06-30", "2016-12-31", "2017-12-31")
CFG = ExperimentConfig("check", ("A", "B"), tuple(GENERATORS), PERIODS, gate="regional_variance_gate_features",
                       seeds=(1,), horizon=20, n_paths=6, max_origins=2, epochs=1, hidden_sizes=(8, 4))


def price_table():
    dates = pd.bdate_range("2015-01-01", "2017-12-31")
    shocks = np.random.default_rng(0).multivariate_normal([0, 0], [[4e-4, 2e-4], [2e-4, 4e-4]], len(dates))
    prices = 50 * np.exp(shocks.cumsum(0))
    return pd.concat([pd.DataFrame(dict(IssueId=name, Date=dates, ClAdjLoc=prices[:, i]))
                      for i, name in enumerate("AB")], ignore_index=True)


@pytest.fixture(scope="module")
def panel():
    return make_panel(price_table(), CFG.universe, PERIODS.start, PERIODS.test_end)


@pytest.fixture(scope="module")
def fitted(panel, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    generators = {name: build(name, CFG, folder / name) for name in GENERATORS}
    for generator in generators.values():
        generator.fit(*split(panel, PERIODS), seed=1)
    return generators


@pytest.mark.parametrize("name", GENERATORS)
def test_generator_contract(fitted, panel, name):
    history = origins_of(panel, CFG)[0].history
    first, again, other = (fitted[name].sample(history, 20, 6, seed=seed) for seed in (3, 3, 4))
    assert first.prices.shape == (6, 21, 2) and np.isfinite(first.prices).all()
    np.testing.assert_allclose(first.prices[:, 0], np.tile(history[-1], (6, 1)), rtol=1e-6)
    np.testing.assert_array_equal(first.prices, again.prices)
    assert not np.array_equal(first.prices[:, 1:], other.prices[:, 1:])
    if name.startswith("nsde"):
        assert first.gates.shape == (6, 20, 2, 3)
        np.testing.assert_allclose(first.gates.sum(-1), 1, atol=1e-5)


def test_later_prices_reach_neither_fit_nor_history(panel):
    origin = origins_of(panel, CFG)[0]
    changed = dataclasses.replace(panel, prices=np.where((panel.dates > origin.date)[:, None], 1., panel.prices))
    for a, b in zip(split(panel, PERIODS), split(changed, PERIODS)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(origins_of(changed, CFG)[0].history, origin.history)


def test_split_and_origins_follow_the_calendar(panel):
    train, validation = split(panel, PERIODS)
    assert len(train) == (panel.dates <= "2016-06-30").sum()
    assert len(train) + len(validation) == (panel.dates <= "2016-12-31").sum()
    origins = origins_of(panel, dataclasses.replace(CFG, max_origins=None))
    assert origins[0].date == max(d for d in panel.dates if d <= "2016-12-31")
    assert all(a.future_end == b.date for a, b in zip(origins, origins[1:]))
    assert origins[-1].future_end <= "2017-12-31"
    np.testing.assert_array_equal(origins[0].history[-1], origins[0].future[0])
    assert origins[0].history.shape == (252, 2) and origins[0].future.shape == (21, 2)


def test_days_without_a_valid_price_for_every_asset_are_dropped():
    table = price_table()
    table.loc[5, "ClAdjLoc"] = 0
    assert len(make_panel(table, ("A", "B"), "2015-01-01", "2017-12-31").dates) == len(table) / 2 - 1
    with pytest.raises(ValueError, match="No prices"):
        make_panel(table, ("A", "C"), "2015-01-01", "2017-12-31")


@pytest.mark.parametrize("calibration", ["gbm_train", "gbm_history"])
def test_gbm_recovers_mean_and_covariance(calibration, tmp_path):
    mean, covariance = np.array([5e-4, -2e-4]), np.array([[4e-4, 1.5e-4], [1.5e-4, 2.5e-4]])
    returns = np.random.default_rng(1).multivariate_normal(mean, covariance, 200_000)
    prices = np.exp(np.clip(returns.cumsum(0), -600, 600))
    gbm = build(calibration, CFG, tmp_path)
    gbm.fit(prices, prices[:0], seed=1)
    sampled = np.diff(np.log(gbm.sample(prices, 100, 2000, seed=2).prices), axis=1).reshape(-1, 2)
    np.testing.assert_allclose(sampled.mean(0), mean, atol=2e-4)
    np.testing.assert_allclose(np.cov(sampled, rowvar=False), covariance, rtol=.03)


def test_run_reuses_finished_work_and_separates_settings(panel, tmp_path, monkeypatch):
    cfg = dataclasses.replace(CFG, generators=("nsde_full", "gbm_history"))
    run = Run(cfg, panel, tmp_path).rollouts()
    saved = {(name, o.date): run.load(name, 1, o).prices for name in cfg.generators for o in run.origins}
    assert {p.name for p in run.folder.iterdir()} == {"config.json", "manifest.json", "models", "paths"}
    table, curves = run.evaluate(), run.autocorrelations()
    assert len(pd.read_csv(run.folder / "metrics.csv")) == len(table) > 0
    assert len(pd.read_csv(run.folder / "autocorrelations.csv")) == len(curves) > 0
    monkeypatch.setattr("experiments.research.runs.build", lambda *a: pytest.fail("work was repeated"))
    again = Run(cfg, panel, tmp_path).rollouts()
    for (name, date), prices in saved.items():
        origin = next(o for o in again.origins if o.date == date)
        np.testing.assert_array_equal(again.load(name, 1, origin).prices, prices)
    assert dataclasses.replace(cfg, n_paths=7).key != cfg.key == dataclasses.replace(cfg, name="other").key
    changed = dataclasses.replace(panel, prices=panel.prices * 2)
    with pytest.raises(ValueError, match="price data changed"):
        Run(cfg, changed, tmp_path)


@pytest.mark.parametrize("change", [dict(universe=("A", "A")), dict(universe="A"), dict(gate="missing"), dict(seeds=()),
                                    dict(horizon=0), dict(name="a/b")])
def test_invalid_settings_are_rejected(change):
    with pytest.raises(ValueError):
        dataclasses.replace(CFG, **change)


def test_configuration_survives_json():
    assert ExperimentConfig(**CFG.to_dict()) == CFG
