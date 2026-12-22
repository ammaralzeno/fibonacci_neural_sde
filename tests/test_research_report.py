"""Figures and tables are made from the evaluation tables, in the units shown on their labels."""
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.research import report
from experiments.research.config import ExperimentConfig
from experiments.research.evaluation import ACF_SERIES, MAX_LAG, METRICS, REAL

GENERATORS = ("nsde_full", "my_model")
ASSETS = ("A", "B", "C")


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    return pd.DataFrame([
        dict(generator=g, seed=1, origin="2018-01-01", asset=a, metric=m, real=0.01, value=0.02, low=0.01, high=0.03,
             error=rng.random() if g == "my_model" else 0.01, paths=10)
        for g in (REAL, *GENERATORS) for a in ASSETS for m in ("invalid_share", *METRICS)])


@pytest.fixture
def curves():
    return pd.DataFrame([dict(generator=g, seed=1, origin="2018-01-01", asset="A", series=s, lag=k, real=0.1, value=0.0)
                         for g in (REAL, *GENERATORS) for s in ACF_SERIES for k in range(1, MAX_LAG + 1)])


def test_summary_uses_the_units_and_names_of_the_figures(table):
    errors = report.summary(table)
    assert list(errors.index) == ["Neural SDE, joint", "my_model", "Other real windows"]
    assert errors.loc["Neural SDE, joint", "Volatility, % per year"] == pytest.approx(0.01 * 100 * 252 ** 0.5)
    assert errors.loc["Neural SDE, joint", "Invalid paths, %"] == pytest.approx(1)
    result = report.comparison(table, "nsde_full").set_index("metric")
    assert (result.generator == "my_model").all()
    difference = errors.loc["my_model"] - errors.loc["Neural SDE, joint"]
    np.testing.assert_allclose(result.difference, difference[result.index])


def test_figures_show_every_generator_and_are_exported_with_their_source(table, curves, tmp_path):
    figures = dict(statistics=report.plot_statistics(table), errors=report.plot_errors(table),
                   autocorrelations=report.plot_autocorrelations(curves))
    assert len(figures["statistics"].axes) == 3 * 4
    assert [t.get_text() for t in figures["errors"].axes[0].get_yticklabels()][1] == "my_model"
    assert len(figures["autocorrelations"].axes) == len(GENERATORS) * len(ACF_SERIES)
    cfg = ExperimentConfig("check", ASSETS, ("nsde_full",))
    run = SimpleNamespace(cfg=cfg, folder=tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(created="now", commit="abc", uncommitted_changes=[],
                                                            prices_sha256="1", origins=[])))
    folder = report.export(run, figures, dict(errors=report.summary(table)), tmp_path / "out")
    assert {p.name for p in folder.iterdir()} == {"statistics.png", "errors.png", "autocorrelations.png", "errors.csv",
                                                  "source.json"}
    assert json.loads((folder / "source.json").read_text())["run"] == f"check/{cfg.key}"
    plt.close("all")
