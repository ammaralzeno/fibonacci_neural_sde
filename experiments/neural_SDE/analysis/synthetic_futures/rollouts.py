"""Monte Carlo rollouts from fixed real origins, cached as one NPZ per (test set, variant, seed, origin).

Each NPZ comes from `end_to_end.pipeline.generate_origin` and holds the synthetic prices, the gate probabilities that
generated every step, the gate evaluated on the real future (`real_gates`), expert drift/diffusion, the history and
the original future. Both variants use the same noise seed per origin (common random numbers), so differences between
variants come from the models, not from the noise.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.neural_SDE.end_to_end.pipeline import generate_origin, vasicek
from experiments.neural_SDE.gating_diagnostics.temporal import origin_seed
from .training import load_model


def rollout_file(s, test_set, variant, seed, ordinal, paths):
    return Path(s["output_dir"]) / "rollouts" / test_set / variant / f"seed_{seed}" / f"origin_{ordinal:05d}_n{paths}.npz"


def ensure_rollouts(runs, sets, s, paths=None, seeds=None, only=None, verbose=True):
    """Generate every missing rollout and return an index of the NPZ files.

    only: optional iterable of (test_set, ordinal) pairs, e.g. the showcase origins.
    """
    paths = paths or s["paths_per_origin"]
    wanted = set(only) if only is not None else None
    rows, started = [], time.time()
    selected = runs if seeds is None else runs[runs.seed.isin(seeds)]
    for run in selected.itertuples():
        runner, created = None, 0
        for name, cohort in sets.items():
            for origin in cohort:
                if wanted is not None and (name, origin["ordinal"]) not in wanted:
                    continue
                output = rollout_file(s, name, run.variant, run.seed, origin["ordinal"], paths)
                if not output.exists():
                    runner = runner or load_model(run.checkpoint)
                    generate_origin(runner, origin, paths, origin_seed(run.seed, origin["issue_id"],
                                                                         origin["origin_date"]), output)
                    created += 1
                rows.append(dict(set=name, ordinal=origin["ordinal"], issue_id=origin["issue_id"],
                                 origin_date=origin["origin_date"], variant=run.variant, seed=run.seed,
                                 paths=paths, file=str(output)))
        if verbose:
            print(f"{run.variant} seed {run.seed}: {created} new rollouts ({time.time() - started:.0f}s elapsed)",
                  flush=True)
    return pd.DataFrame(rows)


def load(file):
    with np.load(file, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def random_walk(origin, count, seed):
    """Driftless geometric random walk with the history's daily log-return volatility (a fair null)."""
    history = np.asarray(origin["history"], float)
    sigma = np.std(np.diff(np.log(history)))
    shocks = np.random.default_rng(seed).normal(-0.5 * sigma ** 2, sigma, size=(count, origin["horizon"]))
    return history[-1] * np.exp(np.concatenate([np.zeros((count, 1)), np.cumsum(shocks, 1)], 1))


def reference_paths(origin, count, seed=1):
    """'Random synthetic' (fixed-parameter Vasicek, as in Statistical_comparison) and a random walk."""
    base = origin_seed(seed, origin["issue_id"], origin["origin_date"])
    return {"vasicek": vasicek(origin, count, base % (2 ** 32) + 1),
            "gbm": random_walk(origin, count, base % (2 ** 32) + 2)}
