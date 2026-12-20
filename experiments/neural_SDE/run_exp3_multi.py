"""Experiment 3: joint-model ablations across portfolios, training periods and MoE gate variants.

Trains every portfolio x period x gate variant x Exp 3 config x seed (skips finished runs), then writes
results.csv and summary.csv to logs/exp3 (change in best validation NLL vs the independent run with the
same gate and seed, the basket's mean correlation and its ceiling -0.5 log det R, mean expert utilization)
and period_gain.png (gain of the learned correlation per portfolio and period).
"""

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from amgm import config as amgm_config
from experiments.neural_SDE.compare_ablations_multi import EXP3_CONFIGS
from experiments.neural_SDE.trainer_cfg.neural_SDE.US_Stocks_Multi import GATE_VARIANTS

PORTFOLIOS = {
    "concentrated": ["00116101", "00169001", "00177301", "00187801"],
    "diversified": ["00138001", "00107801", "00141402", "00116101"],
    "high-correlation": ["00666901", "00882301", "01239501", "01268901"],
}
PERIODS = {"2015-2017": ("2014-12-31", "2017-12-31"), "2018-2020": ("2016-12-31", "2020-12-31"), "2014-2020": ("2014-12-31", "2020-12-31")}
SEEDS = (42, 43, 44, 45, 46, 47)
LOG_ROOT = amgm_config.work_dir("neural_SDE") / "logs" / "train_neural_SDE_multi"
SCRIPT = Path(__file__).parent / "train_neural_SDE_multi.py"


def run_name(pf, period, gate, config, seed):
    return f"int_{pf}_{period}_{gate}_{config}_s{seed}"


def train(job):
    pf, period, gate, config, seed = job
    name = run_name(*job)
    if (LOG_ROOT / name / "metrics.csv").exists():
        return
    start, end = PERIODS[period]
    cmd = [sys.executable, str(SCRIPT), "--trainer_cfg", config, "--gate", gate, "--seed", str(seed), "--run-name", name,
           "--start-date", start, "--end-date", end, "--issue-ids", *PORTFOLIOS[pf]]
    subprocess.run(cmd, cwd=SCRIPT.parent, check=True, capture_output=True)


def correlation_stats(job):
    """Mean off-diagonal correlation and ceiling -0.5 log det R of a run's training increments."""
    # BaseLoader: hparams.yaml contains python/name tags that safe_load rejects
    hparams = yaml.load((LOG_ROOT / run_name(*job) / "hparams.yaml").read_text(), Loader=yaml.BaseLoader)
    corr = np.asarray(hparams["model_cfg"]["corr_init"], dtype=float)
    return corr[~np.eye(len(corr), dtype=bool)].mean(), -0.5 * np.linalg.slogdet(corr)[1]


def plot_period_gain(results, gate, output_file):
    """Gain of the learned correlation (best validation NLL vs independent) per portfolio and period."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    corr_only = results[(results["config"] == "exp3_corr_only") & (results["gate"] == gate)]
    for portfolio, group in corr_only.groupby("portfolio"):
        stats = group.groupby("period")["delta"].agg(["mean", "std"]).reindex(list(PERIODS))
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], marker="o", capsize=4, label=portfolio)
    ax.axhline(0, color="black", linewidth=0.8, label="Independent baseline")
    ax.set_ylabel("delta best validation NLL vs independent")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def collect(jobs):
    rows = []
    for job in jobs:
        val = pd.read_csv(LOG_ROOT / run_name(*job) / "metrics.csv")
        val = val.dropna(subset=["val/loss_sde"]).drop_duplicates(subset="epoch", keep="first")
        best = val.loc[val["val/loss_sde"].idxmin()]
        rows.append({**dict(zip(("portfolio", "period", "gate", "config", "seed"), job)), "nll": best["val/loss_sde"],
                     **{f"pi_e{k}": best[f"val/pi_mean_e{k}"] for k in range(3)}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--portfolios", nargs="*", default=list(PORTFOLIOS))
    parser.add_argument("--periods", nargs="*", default=list(PERIODS))
    parser.add_argument("--gates", nargs="*", default=list(GATE_VARIANTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = parser.parse_args()

    jobs = list(itertools.product(args.portfolios, args.periods, args.gates, EXP3_CONFIGS, args.seeds))
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(train, jobs))

    results = collect(jobs)
    keys = ["portfolio", "period", "gate", "seed"]
    base = results[results["config"] == "exp3_independent"].set_index(keys)["nll"]
    results["delta"] = results["nll"].values - base.reindex(pd.MultiIndex.from_frame(results[keys])).values
    out = LOG_ROOT.parent / "exp3"
    out.mkdir(exist_ok=True)
    results.to_csv(out / "results.csv", index=False)
    summary = results.groupby(["portfolio", "period", "gate", "config"], sort=False).agg(
        delta_mean=("delta", "mean"), delta_std=("delta", "std"), nll_mean=("nll", "mean"),
        pi_e0=("pi_e0", "mean"), pi_e1=("pi_e1", "mean"), pi_e2=("pi_e2", "mean")).round(3)
    stats = {key: correlation_stats((*key, "exp3_independent", args.seeds[0])) for key in set(summary.index.droplevel("config"))}
    summary.insert(0, "mean_corr", [stats[key[:3]][0] for key in summary.index])
    summary.insert(1, "ceiling", [stats[key[:3]][1] for key in summary.index])
    summary.round(3).to_csv(out / "summary.csv")
    plot_period_gain(results, args.gates[0], out / "period_gain.png")
    print(summary.round(3).to_string())
