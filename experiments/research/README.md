# Research experiments

The experiments of the paper share one procedure: split the prices by date, fit every generator on the same training
prices, sample paths from the same origins, compare them with the real prices, and export figures and tables.
The modules here do that once, so that a new experiment is mostly a configuration.

| File | Contains |
|---|---|
| `config.py` | `ExperimentConfig`: stocks, periods, generators, gate preset, seeds, horizon, number of paths |
| `data.py` | Prices of the shared trading days, the split, and the forecast origins |
| `generators/` | Neural SDE (joint and single-asset), correlated GBM, Vasicek |
| `runs.py` | `Run`: trains and samples what is missing and keeps it in one folder |
| `evaluation.py` | Metrics per path, autocorrelations, and the paired comparison of generators |
| `report.py` | Figures and small tables, exported to `Results/<experiment>/` |
| `strategies/` | Interface and shared assumptions for the trading strategies (F1-F10); no strategy exists yet |
| `notebooks/` | One notebook per experiment: question, configuration, figures and conclusions |

## Run an experiment

```bash
pip install -e ".[dev]"
QUICK=1 jupyter nbconvert --to notebook --execute --output-dir /tmp experiments/research/notebooks/04_univariate_fidelity.ipynb
```

`QUICK=1` uses two stocks, one seed, one origin and 50 paths. It shows that the notebook works; its numbers mean
nothing and stay in the run folder. Without it, the full configuration runs and the figures go to `Results/`.

A run is stored in `workspace/neural_SDE/research/<name>/<hash of the configuration>/`, which git ignores:

- `config.json` and `manifest.json`: settings, commit, uncommitted changes, hash of the prices, origins
- `models/` and `paths/`: reused when the same configuration runs again
- `metrics.csv` and `autocorrelations.csv`: written again from the paths each time

Changing any setting starts a new folder. Changing the *code* does not: the run then warns that its paths come from
another commit. Delete the run folder to make them again.

## Add a generator

1. Write a class with `fit(train, validation, *, seed)` and `sample(history, horizon, n_paths, *, seed)`, as described
   in `generators/base.py`. Real prices go in, and prices of shape `(n_paths, horizon + 1, N)` come out.
2. Register it in `GENERATORS` in `generators/__init__.py`, and give it a name for the figures in `report.py`.

`tests/test_research_base.py` then checks its output shape, its first price and its seeds.

## Add a metric

1. Put the calculation in `experiments/neural_SDE/path_metrics.py`, with a test on data where the answer is known.
2. Register it in `METRICS` in `evaluation.py` with one of the helpers there: `statistic` for a property of one window,
   `distance` for a distance between a path and the real window. Add its label and unit in `report.py`.

These metrics see one stock at a time. Cross-asset and portfolio metrics (S10-S17) need a function next to `evaluate`
that receives all assets of a path together.

## Add an experiment

1. Copy `notebooks/00_template.ipynb`, and write down the question, the main metric and the decision rule first.
2. Keep functions in the modules. A test fails if a notebook defines one.
3. Before committing, remove the outputs with `python -m experiments.research.clear_outputs`. A test checks this too.

## Reading the results

- **Yardstick.** The rows "Other real windows" compare other years of the same stock with the test year. A generator is
  good when its error is close to theirs.
- **Few observations.** With a horizon of 252 days, 2018-2020 holds three separate windows per stock. More paths reduce
  the noise of the simulation, not the uncertainty about the real data.
- **Independent unit.** `compare` treats the stock as the unit. With 4 stocks no p-value can fall below about 0.125.
- **Periods.** `PERIODS["proposal"]` stands in until the team has decided T1-T2.
