"""Settings for comparing the Original MoE with regional variance + gate features.

The experiment protocol is the end-to-end paper profile (`end_to_end.config.configuration(profile="paper")`):
50 generator stocks, adjusted close prices 2014-12-31 .. 2017-12-31, 252-day windows, random 80/20 window split.
Only the analysis-specific settings (seeds, test sets, Monte Carlo budget, output folder) are added here.
"""
from copy import deepcopy
from pathlib import Path

from experiments.neural_SDE.end_to_end.config import GATE_INPUT_VARIANTS, configuration

REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_ROOT = REPO_ROOT / "workspace" / "neural_SDE" / "analysis" / "synthetic_futures"


def _without_control(options):
    return {key: value for key, value in options.items() if key != "comparison_baseline"}


# Original MoE = the repository default: entropy reward (beta 0.1 -> 0.01), gate reads h = [Z_t || f_t].
VARIANTS = {
    "baseline": {},
    "regional_variance_gate_features": _without_control(GATE_INPUT_VARIANTS["regional_variance_gate_features"]),
}
LABELS = {
    "baseline": "Original MoE",
    "regional_variance_gate_features": "RV + gate features",
    "vasicek": "Random synthetic (Vasicek)",
    "gbm": "Random walk (GBM, hist. vol)",
    "real": "Original future",
}
DESCRIPTIONS = {
    "baseline": "entropy reward (beta 0.1 -> 0.01), T = 1, gate input h = [Z_t || f_t] (encoder + 7 Fibonacci distances)",
    "regional_variance_gate_features": ("regional-variance reward (beta 7 -> 1.5), balance lambda 2, temperature 5 -> 0.5, "
                                        "gate input = 14 price_v1 features only"),
}

# Categorical slots 1-2 of the validated reference palette (variants never share a chart with Fibonacci lines).
VARIANT_COLORS = {"baseline": "#257de0", "regional_variance_gate_features": "#f47230",
                  "vasicek": "#6a4ce2", "gbm": "#8c8c8c", "real": "#191919"}
EXPERTS = ("Bounce", "Break", "Hover")
PROBS = ("p_bounce", "p_break", "p_hover")
# Validated all-pairs (CVD dE >= 10, normal-vision dE >= 21) and distinct from the rollout-panel colours.
EXPERT_COLORS = {"Bounce": "#ec4647", "Break": "#f2a600", "Hover": "#00b894"}
FSM_TO_EXPERT = {"pullback": "Bounce", "breakout": "Break", "hover": "Hover"}
# Colours of Statistical_comparison.ipynb's rollout figure, kept for familiarity.
PATH_COLORS = {"history": "#191919", "synthetic": "#257de0", "random": "#6a4ce2", "original": "#008a17",
               "fib": "#f47230", "start": "#191919"}

TEST_SETS = ("in_sample", "out_of_time", "unseen_stocks")
SET_LABELS = {
    "in_sample": "In-sample (training stocks, 2016-17)",
    "out_of_time": "Out-of-time (training stocks, 2018-20)",
    "unseen_stocks": "Unseen stocks (2018-20)",
}


def settings(quick=False, run_name=None, seeds=(1, 2, 3)):
    """Return the experiment cfg (for the end-to-end helpers) plus the analysis budget."""
    cfg = configuration(profile="paper")
    cfg.update(variants=deepcopy(VARIANTS), generator_seeds=list(seeds),
               data_path=str(REPO_ROOT / cfg["data_path"]), universe_path=str(REPO_ROOT / cfg["universe_path"]))
    analysis = dict(
        horizon=100,                     # future steps per origin (as in the paper and the screenshot)
        paths_per_origin=100,            # Monte Carlo paths for aggregate statistics
        showcase_paths=500,              # Monte Carlo paths for the showcase fan charts
        in_sample_origins_per_stock=4,   # non-overlapping 100-day futures inside the training period
        test_origins_per_stock=10,       # cap; 2018-20 holds about 7 consecutive non-overlapping futures
        unseen_stocks=50,                # stocks never seen by the generator
        threads=4,
        bootstrap=1000,
    )
    if quick:
        cfg.update(num_stocks=3, generator_seeds=[1], generator_epochs=3)
        analysis.update(paths_per_origin=20, showcase_paths=60, in_sample_origins_per_stock=2,
                        test_origins_per_stock=3, unseen_stocks=3, bootstrap=200)
    name = run_name or ("quick" if quick else "paper_core_pair")
    return dict(experiment=cfg, run_name=name, output_dir=OUTPUT_ROOT / name, quick=quick, **analysis)


def configure_torch(threads):
    """Import the legacy generator first: it sets 16 threads at import time, then apply ours."""
    import torch
    from experiments.neural_SDE.generate_samples import _rollout_sde  # noqa: F401
    torch.set_num_threads(threads)
