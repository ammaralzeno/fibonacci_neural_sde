"""Experiments 4 and 5: marginal realism and cross-asset dependence of the joint model.

For every portfolio x period x gate variant x seed, paired MC rollouts (same forecast origins and noise) of the
Exp 3 configurations are compared with the real futures and a Vasicek baseline using the metrics of the white
paper (Sec. 3.2) plus cross-asset dependence metrics. Writes per-group CSVs, summaries and figures to
workspace/neural_SDE/logs/exp45_eval/.
"""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import amgm.utils.common as common
from amgm.data.neural_SDE_multi import MultiAssetNeuralSDEDataset
from amgm.utils.threads import configure_threads
from experiments.neural_SDE.compare_ablations_multi import EXP3_CONFIGS
from experiments.neural_SDE.generate_samples_multi import (
    _load_multi_checkpoint, _rollout_sde_multi, _select_forecast_origins, fetch_original_future_multi,
)
from experiments.neural_SDE.path_metrics import (
    EVENTS, FIB_LEVELS, conditional_stats, correlation_error, cross_correlation, fib_distance, fib_event_counts,
    js_distance, ks_distance, lag1_autocorr, max_drawdown, simple_returns, simulate_vasicek, tail_dependence,
)
from experiments.neural_SDE.run_exp3_multi import LOG_ROOT, PERIODS, PORTFOLIOS, SEEDS, run_name
from experiments.neural_SDE.trainer_cfg.neural_SDE.US_Stocks_Multi import GATE_VARIANTS

N_ORIGINS, MC_PATHS, N_STEPS, EPS = 200, 20, 100, 0.02  # EPS: Fibonacci state-machine tolerance
OUT = LOG_ROOT.parent / "exp45_eval"
TABLES = ("marginals", "js", "dependence", "fib_counts")


def describe(paths, origin, lo, span):
    """Per-source arrays for (P, T + 1, N) paths started at forecast origins `origin`; lo/span: (O, N) history scale."""
    normalized = (paths - lo[origin][:, None, :]) / span[origin][:, None, :]
    by_asset = paths.swapaxes(1, 2)
    ret = simple_returns(by_asset).swapaxes(1, 2)
    return dict(
        ret=ret,
        dist=fib_distance(normalized),
        mdd=max_drawdown(by_asset),
        ac_ret=lag1_autocorr(ret.swapaxes(1, 2)),
        ac_abs=lag1_autocorr(np.abs(ret).swapaxes(1, 2)),
        xcorr=cross_correlation(ret),
        corr=np.corrcoef(ret.reshape(-1, ret.shape[-1]), rowvar=False),
        counts=sum(fib_event_counts(normalized[p, :, a]) for p in range(len(paths)) for a in range(paths.shape[-1])),
    )


def evaluate_group(pf, period, gate, seed):
    tag = f"{pf}_{period}_{gate}_s{seed}"
    (OUT / "groups").mkdir(parents=True, exist_ok=True)
    if (OUT / "groups" / f"{tag}_dependence.csv").exists():
        return
    models = {
        c: _load_multi_checkpoint(next((LOG_ROOT / run_name(pf, period, gate, c, seed) / "checkpoints").glob("*.ckpt"))).eval()
        for c in EXP3_CONFIGS
    }
    dset_cfg = dict(next(iter(models.values())).dset_cfg, max_windows=None)
    dataset = MultiAssetNeuralSDEDataset(**dset_cfg, rng_seed=seed)

    # Origins with a complete real future, identical for every source
    samples = [dataset[i] for i in _select_forecast_origins(range(len(dataset) - N_STEPS + 1), N_ORIGINS, seed)]
    hist = np.stack([(s.price_window * s.sample_range + s.sample_min).numpy() for s in samples])  # (O, w, N)
    lo, span = hist.min(axis=1), np.maximum(np.ptp(hist, axis=1), 1e-8)
    origin = np.repeat(np.arange(len(samples)), MC_PATHS)
    real = np.stack([fetch_original_future_multi(dataset, s.test_dates, N_STEPS) for s in samples])  # (O, T + 1, N)

    sources, valid_frac = {"real": describe(real, np.arange(len(samples)), lo, span)}, {"real": 1.0}
    x0 = ((hist[:, -1] - lo) / span)[origin]
    vasicek = simulate_vasicek(x0, N_STEPS, np.random.default_rng(seed)).swapaxes(1, 2)
    sources["vasicek"], valid_frac["vasicek"] = describe(vasicek * span[origin][:, None] + lo[origin][:, None], origin, lo, span), 1.0

    batch = {"price_window_original": torch.from_numpy(hist).repeat_interleave(MC_PATHS, dim=0).float()}
    for config, model in models.items():
        paths = _rollout_sde_multi(model, batch, N_STEPS, float(dset_cfg.get("dt", 1.0)), seed)
        valid = np.array([all(common.sanity_check_path(p[:, a]) for a in range(paths.shape[-1])) for p in paths])
        sources[config], valid_frac[config] = describe(paths[valid], origin[valid], lo, span), valid.mean()

    ref, tables = sources["real"], {t: [] for t in TABLES}
    for src, d in sources.items():
        meta = dict(portfolio=pf, period=period, gate=gate, seed=seed, source=src)
        for a in range(real.shape[-1]):
            tables["marginals"].append(dict(
                meta, asset=a, mean_return=d["ret"][..., a].mean(), vol=d["ret"][..., a].std(axis=1).mean(),
                mdd=d["mdd"][:, a].mean(), ac_ret=d["ac_ret"][:, a].mean(), ac_abs=d["ac_abs"][:, a].mean(),
                fib_dist=d["dist"][..., a].mean(), ks_ret=ks_distance(d["ret"][..., a], ref["ret"][..., a]),
                ks_fib_dist=ks_distance(d["dist"][..., a], ref["dist"][..., a]),
            ))
        for row, event in enumerate(EVENTS):
            tables["js"].append(dict(meta, event=event, js=js_distance(d["counts"][row], ref["counts"][row])))
            tables["fib_counts"] += [dict(meta, event=event, level=lvl, count=c) for lvl, c in zip(FIB_LEVELS, d["counts"][row])]
        corr_mae, corr_fro = correlation_error(ref["ret"], d["ret"])
        lower, upper = tail_dependence(d["ret"])
        tables["dependence"].append(dict(
            meta, valid_frac=valid_frac[src], corr_mae=corr_mae, corr_fro=corr_fro,
            xcorr_mae=np.abs(d["xcorr"] - ref["xcorr"]).mean(), tail_lower=lower, tail_upper=upper,
            **conditional_stats(d["ret"], d["dist"][:, :-1], EPS),
        ))
    np.savez(OUT / "groups" / f"{tag}_corr.npz", **{src: d["corr"] for src, d in sources.items()})
    for name in TABLES:
        pd.DataFrame(tables[name]).to_csv(OUT / "groups" / f"{tag}_{name}.csv", index=False)


def load(name):
    return pd.concat([pd.read_csv(f) for f in sorted((OUT / "groups").glob(f"*_{name}.csv"))], ignore_index=True)


def over_seeds(frame, keys):
    """Mean and sd over seeds of every numeric column."""
    out = frame.groupby(keys, sort=False).agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.round(4)


def summarize():
    keys = ["portfolio", "period", "gate", "source"]
    marginals = load("marginals").drop(columns="asset").groupby(keys + ["seed"], sort=False).mean().reset_index()
    real = marginals[marginals["source"] == "real"].set_index(keys[:3] + ["seed"])
    for col in ("mean_return", "vol", "mdd"):
        ref = real[col].reindex(pd.MultiIndex.from_frame(marginals[keys[:3] + ["seed"]])).values
        marginals[f"{col}_absdiff"] = (marginals[col] - ref).abs()
        marginals[f"{col}_reldiff"] = marginals[f"{col}_absdiff"] / np.abs(ref)
    js = load("js").pivot_table(index=keys + ["seed"], columns="event", values="js").reset_index()
    dependence = load("dependence")
    tables = {
        "exp4_marginals_summary": over_seeds(marginals.drop(columns="seed"), keys),
        "exp4_fib_js_summary": over_seeds(js.drop(columns="seed"), keys),
        "exp5_dependence_summary": over_seeds(dependence.drop(columns="seed"), keys),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv")
        print(f"\n{name}\n{table.to_string()}")
    plot_figures(load("fib_counts"))


def plot_figures(counts):
    """Fibonacci event histograms (paper Fig. 5 layout) and seed-42 correlation heatmaps per portfolio."""
    sources = {"real": "Original", "vasicek": "Vasicek", "exp3_independent": "Independent NSDE", "exp3_full": "Joint NSDE"}
    for (pf, period, gate), group in counts.groupby(["portfolio", "period", "gate"]):
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 6.4), sharex=True)
        for ax, event in zip(axes, EVENTS):
            for k, (src, label) in enumerate(sources.items()):
                c = group[(group["source"] == src) & (group["event"] == event)].groupby("level")["count"].sum()
                ax.bar(np.arange(len(c)) + (k - 1.5) * 0.2, c / c.sum(), width=0.2, alpha=0.7, label=label)
            ax.set_title(event, fontsize=10)
            ax.set_ylabel("Event proportion", fontsize=8)
        axes[-1].set_xticks(range(len(FIB_LEVELS)), [f"{x:.3f}" for x in FIB_LEVELS], rotation=45)
        axes[0].legend(fontsize=6)
        fig.savefig(OUT / f"fib_events_{pf}_{period}_{gate}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        corr = np.load(OUT / "groups" / f"{pf}_{period}_{gate}_s{group['seed'].min()}_corr.npz")
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
        for ax, (src, label) in zip(axes, [s for s in sources.items() if s[0] != "vasicek"]):
            im = ax.imshow(corr[src], vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_title(label, fontsize=9)
        fig.colorbar(im, ax=axes, fraction=0.02)
        fig.savefig(OUT / f"correlation_{pf}_{period}_{gate}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    configure_threads()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--portfolios", nargs="*", default=list(PORTFOLIOS))
    parser.add_argument("--periods", nargs="*", default=["2015-2017"], choices=list(PERIODS))
    parser.add_argument("--gates", nargs="*", default=["baseline"], choices=list(GATE_VARIANTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = parser.parse_args()

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda job: evaluate_group(*job), itertools.product(args.portfolios, args.periods, args.gates, args.seeds)))
    summarize()
