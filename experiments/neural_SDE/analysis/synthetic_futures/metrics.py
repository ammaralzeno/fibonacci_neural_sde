"""Scores for synthetic vs original futures, Fibonacci events and gate-event alignment.

Conventions
-----------
* Prices are scaled by the origin's 252-day history: (p - min) / (max - min), the y-axis of the rollout figure.
  The Fibonacci levels are then fixed at 0, .236, ..., 1 for the whole future (as in Statistical_comparison).
* Events come from the repository FSM (`detect_fibonacci_interactions`) on those fixed levels and map to experts:
  pullback -> Bounce, breakout -> Break, hover -> Hover. The *decision step* d is the exit step for Bounce/Break and
  the emission step for Hover; the gate that generated the move into d is gates[d - 1] (offset -1).
* Real-future gates (`real_gates`) are the model's gate on the real price windows; synthetic gates are the ones
  that generated each synthetic step. Both are compared with the event that actually happened on that path.
* Uncertainty: stock-cluster bootstrap (windows of one stock are not independent), paired sign-flip tests on
  per-stock means, Holm correction across metrics.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import kurtosis

from experiments.neural_SDE.end_to_end.measurements import holm, price_metrics, sign_permutation
from experiments.neural_SDE.fibonacci_state_detection import detect_fibonacci_interactions
from experiments.neural_SDE.gating_diagnostics.statistics import RATIOS, window_features
from experiments.neural_SDE.gating_diagnostics.temporal import evaluate_windows
from .config import EXPERTS, FSM_TO_EXPERT, PROBS
from .rollouts import load, reference_paths
from .training import load_model

QUANTILES = np.array([.05, .10, .25, .50, .75, .90, .95])
EVENT_ROWS = (*EXPERTS, "Timeout")
OFFSETS = range(-5, 6)
LOG_METRICS = {"crps", "err_mean", "err_median", "width90", "terminal_err_mean"}
LOWER_IS_BETTER = {"crps": True, "err_mean": True, "err_median": True, "cal_err90": True, "cal_err50": True,
                   "width90": None, "terminal_err_mean": True}


# ---------------------------------------------------------------- path-level scores

def scale(prices, history):
    low = float(np.min(history))
    return (np.asarray(prices, float) - low) / max(float(np.ptp(history)), 1e-8)


def crps_ensemble(samples, y):
    """CRPS of an ensemble per column: E|X - y| - 0.5 E|X - X'| (exact for the empirical distribution)."""
    x = np.sort(samples, axis=0)
    n = len(x)
    weights = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    return np.abs(x - y).mean(0) - (weights * x).sum(0) / n ** 2


def ensemble_scores(paths, real):
    """Per-step scores of an (n, H+1) ensemble against the (H+1,) real path; both history-scaled."""
    x, y, y0 = paths[:, 1:], real[1:], real[0]
    q = dict(zip(QUANTILES, np.quantile(x, QUANTILES, axis=0)))
    mean = x.mean(0)
    return dict(
        crps=crps_ensemble(x, y), err_mean=np.abs(mean - y), err_median=np.abs(q[.5] - y),
        cover50=(q[.25] <= y) & (y <= q[.75]), cover80=(q[.10] <= y) & (y <= q[.90]),
        cover90=(q[.05] <= y) & (y <= q[.95]), width50=q[.75] - q[.25], width90=q[.95] - q[.05],
        pit=(x < y).mean(0) + .5 * (x == y).mean(0),
        direction_hit=np.sign(mean - y0) == np.sign(y - y0))


def path_statistics(prices):
    stats = price_metrics(prices)
    if stats:
        returns = np.diff(prices) / prices[:-1]
        stats["excess_kurtosis"] = float(kurtosis(returns)) if np.std(returns) > 0 else np.nan
    return stats


# ---------------------------------------------------------------- Fibonacci events

def detect_events(normalized):
    """FSM events on fixed levels: list of (expert or 'Timeout', level index, entry step, decision step)."""
    events = []
    for event in detect_fibonacci_interactions(normalized, RATIOS):
        kind = event["event_type"].value
        decision = event["output_index"] if kind == "hover" else event["exit_index"]
        level = int(np.abs(RATIOS - event["fib_level"]).argmin())
        events.append((FSM_TO_EXPERT.get(kind, "Timeout"), level, int(event["entry_index"]), int(decision)))
    return events


class EventAccumulator:
    """Per-origin event counts by type and level, gate sums at d-1 and gate-winner counts."""
    def __init__(self):
        self.n = {e: 0 for e in EVENT_ROWS}
        self.levels = {e: np.zeros(len(RATIOS), int) for e in EVENT_ROWS}
        self.p_sum = {e: np.zeros(3) for e in EXPERTS}
        self.wins = {e: np.zeros(3, int) for e in EXPERTS}
        self.gated = {e: 0 for e in EXPERTS}
        self.steps, self.base_sum = 0, np.zeros(3)

    def add_path(self, events, gates, steps):
        self.steps += steps
        if gates is not None:
            self.base_sum += gates[:steps].sum(0)
        for expert, level, _, decision in events:
            self.n[expert] += 1
            self.levels[expert][level] += 1
            if gates is not None and expert != "Timeout" and 1 <= decision <= steps:
                p = gates[decision - 1]
                self.p_sum[expert] += p
                self.wins[expert][int(np.argmax(p))] += 1
                self.gated[expert] += 1

    def rows(self, identity, source, has_gates):
        out = [dict(identity, source=source, event="ALL", n=self.steps,
                    **{f"sum_{p}": (self.base_sum[k] if has_gates else np.nan) for k, p in enumerate(PROBS)})]
        for e in EVENT_ROWS:
            row = dict(identity, source=source, event=e, n=self.n[e],
                       **{f"level_{i}": int(c) for i, c in enumerate(self.levels[e])})
            if e != "Timeout":
                row.update(gated=self.gated[e] if has_gates else 0,
                           **{f"sum_{p}": (self.p_sum[e][k] if has_gates else np.nan) for k, p in enumerate(PROBS)},
                           **{f"win_{x.lower()}": int(self.wins[e][k]) for k, x in enumerate(EXPERTS)})
            out.append(row)
        return out


# ---------------------------------------------------------------- one origin

def score_origin(payload, origin, identity, real_events, path_rows=20, geometry=False):
    """All per-origin tables for one generator run (identity carries variant and seed)."""
    history = np.asarray(payload["history"], float)
    prices = np.asarray(payload["prices"], float)
    real = scale(origin["future"], history)
    steps = len(real) - 1
    valid = np.isfinite(prices).all(1) & (prices > 0).all(1)
    x = scale(prices[valid], history)
    gates = payload.get("gates")
    gates = gates[valid] if gates is not None else None
    real_gates = payload.get("real_gates")
    out = dict(steps=None, summary=None, paths=[], events=[], real_events=[], aligned=[], geometry=None)
    if not len(x):  # every path diverged (non-finite or non-positive): only the invalid rate is meaningful
        out["summary"] = dict(identity, paths=len(prices), valid_rate=0.,
                              sanity_rate=float(np.mean(payload.get("sanity_valid", valid))))
        return out

    scores = ensemble_scores(x, real)
    out["steps"] = pd.DataFrame(dict(step=np.arange(1, steps + 1), **scores)).assign(**identity)
    terminal = prices[valid, -1] / prices[valid, 0] - 1
    summary = dict(identity, paths=len(prices), valid_rate=float(valid.mean()),
                   sanity_rate=float(np.mean(payload["sanity_valid"])) if "sanity_valid" in payload else np.nan,
                   **{k: float(np.mean(v)) for k, v in scores.items() if k not in ("pit",)},
                   pit_terminal=float(scores["pit"][-1]), terminal_err_mean=float(scores["err_mean"][-1]),
                   real_terminal_return=float(origin["future"][-1] / origin["future"][0] - 1),
                   synthetic_terminal_return_mean=float(terminal.mean()),
                   synthetic_terminal_return_std=float(terminal.std()))
    summary["cal_err90"] = abs(summary["cover90"] - .9)
    summary["cal_err50"] = abs(summary["cover50"] - .5)
    if gates is not None:
        summary.update({f"syn_{p}": float(gates[:, :steps, k].mean()) for k, p in enumerate(PROBS)})
    if real_gates is not None:
        summary.update({f"real_{p}": float(real_gates[:steps, k].mean()) for k, p in enumerate(PROBS)})
    out["summary"] = summary

    for i in range(min(path_rows, len(x))):
        out["paths"].append(dict(identity, path_id=i, **path_statistics(prices[valid][i])))
    synthetic = EventAccumulator()
    for i in range(len(x)):
        synthetic.add_path(detect_events(x[i]), gates[i] if gates is not None else None, steps)
    out["events"] += synthetic.rows(identity, "synthetic", gates is not None)

    if real_gates is not None:
        real_acc = EventAccumulator()
        real_acc.add_path(real_events, real_gates, steps)
        out["events"] += real_acc.rows(identity, "real", True)
        dates = np.asarray(origin["dates"]).astype(str)
        for expert, level, entry, decision in real_events:
            if expert == "Timeout" or not 1 <= decision <= steps:
                continue
            p = real_gates[decision - 1]
            out["real_events"].append(dict(identity, event=expert, level=level, entry=entry, decision=decision,
                                           decision_date=dates[decision],
                                           **{q: float(p[k]) for k, q in enumerate(PROBS)}))
            for offset in OFFSETS:
                t = decision + offset
                if 0 <= t <= steps:
                    out["aligned"].append(dict(identity, event=expert, offset=offset,
                                               **{q: float(real_gates[t, k]) for k, q in enumerate(PROBS)}))
        if geometry:
            windows = np.lib.stride_tricks.sliding_window_view(np.r_[history[:-1], origin["future"]], 252)
            _, _, distance, movement, nearest = window_features(windows)
            out["geometry"] = pd.DataFrame(dict(step=np.arange(len(windows)), distance=distance, movement=movement,
                                                level=nearest, **{q: real_gates[:, k] for k, q in enumerate(PROBS)}
                                                )).assign(**identity)
    return out


# ---------------------------------------------------------------- all origins

TABLES = ("steps", "summary", "paths", "events", "real_events", "aligned", "geometry")


def future_year(origin):
    """Calendar year of the middle day of the original future (the period the scores describe)."""
    dates = origin["dates"]
    return int(str(dates[len(dates) // 2])[:4])


def compute_metrics(index, sets, s, force=False, verbose=True):
    """Score every rollout in `index` (plus the reference generators) and cache the tables as parquet."""
    folder = Path(s["output_dir"]) / "metrics"
    files = {name: folder / f"{name}.parquet" for name in TABLES}
    if not force and all(f.exists() for f in files.values()):
        return {name: pd.read_parquet(f) for name, f in files.items()}
    origins = {(o["set"], o["ordinal"]): o for cohort in sets.values() for o in cohort}
    real_events, parts = {}, {name: [] for name in TABLES}
    geometry_seed = int(index.seed.min())

    def collect(result):
        for name in TABLES:
            value = result[name]
            if value is None or (isinstance(value, list) and not value):
                continue
            parts[name].append(value if isinstance(value, pd.DataFrame) else
                               pd.DataFrame([value] if isinstance(value, dict) else value))

    started = time.time()
    for count, row in enumerate(index.itertuples(), 1):
        origin = origins[(row.set, row.ordinal)]
        key = (row.set, row.ordinal)
        if key not in real_events:
            real_events[key] = detect_events(scale(origin["future"], origin["history"]))
        identity = dict(set=row.set, ordinal=row.ordinal, issue_id=row.issue_id, origin_date=row.origin_date,
                        year=future_year(origin), variant=row.variant, seed=row.seed)
        collect(score_origin(load(row.file), origin, identity, real_events[key],
                             geometry=row.seed == geometry_seed))
        if verbose and count % 500 == 0:
            print(f"scored {count}/{len(index)} rollouts ({time.time() - started:.0f}s)", flush=True)
    for key, origin in origins.items():
        if key not in real_events:
            continue
        base = dict(set=key[0], ordinal=key[1], issue_id=origin["issue_id"], origin_date=origin["origin_date"],
                    year=future_year(origin), seed=1)
        for name, prices in reference_paths(origin, s["paths_per_origin"]).items():
            collect(score_origin(dict(history=origin["history"], prices=prices), origin,
                                 dict(base, variant=name), real_events[key]))
        parts["paths"].append(pd.DataFrame([dict(base, variant="real", path_id=0,
                                                 **path_statistics(np.asarray(origin["future"], float)))]))
        real_acc = EventAccumulator()
        real_acc.add_path(real_events[key], None, len(origin["future"]) - 1)
        parts["events"].append(pd.DataFrame(real_acc.rows(dict(base, variant="real"), "real", False)))
    tables = {name: (pd.concat(p, ignore_index=True) if p else pd.DataFrame()) for name, p in parts.items()}
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(files[name], index=False)
    if verbose:
        print(f"scored {len(index)} rollouts and references in {time.time() - started:.0f}s", flush=True)
    return tables


# ---------------------------------------------------------------- inference helpers

def cluster_bootstrap(values, clusters, samples=1000, seed=1, statistic="mean"):
    """Mean (or median) with a 95% stock-cluster bootstrap interval."""
    frame = pd.DataFrame(dict(v=values, c=clusters)).dropna()
    if frame.empty:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    if statistic == "median":
        groups = [g.to_numpy() for _, g in frame.groupby("c").v]
        draws = [np.median(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
                 for _ in range(samples)]
        return float(frame.v.median()), *np.quantile(draws, [.025, .975])
    grouped = frame.groupby("c").v.agg(["sum", "count"])
    counts = rng.multinomial(len(grouped), np.full(len(grouped), 1 / len(grouped)), samples)
    draws = (counts @ grouped["sum"].to_numpy()) / np.maximum(counts @ grouped["count"].to_numpy(), 1)
    return float(grouped["sum"].sum() / grouped["count"].sum()), *np.quantile(draws, [.025, .975])


def summarise(summary, metrics, by=("set", "variant"), samples=1000, statistic="mean"):
    """Mean/median and stock-cluster CI of per-origin metrics (seeds pooled; each origin-seed is one observation)."""
    rows = []
    for keys, group in summary.groupby(list(by)):
        for metric in metrics:
            mean, low, high = cluster_bootstrap(group[metric], group.issue_id, samples, statistic=statistic)
            rows.append(dict(zip(by, keys if isinstance(keys, tuple) else (keys,)), metric=metric,
                             mean=mean, ci_low=low, ci_high=high, origins=group.ordinal.nunique()))
    return pd.DataFrame(rows)


def paired_comparison(summary, metrics, a, b, samples=1000):
    """b vs a per origin (seeds averaged first), stock-cluster CI, sign-flip p-value on stock means, Holm per set.

    Error-type metrics (LOG_METRICS) are compared as log(b / a): robust to a few exploding paths, and
    exp(mean_difference) is the typical ratio (0.9 = b's error is 10% smaller). Others are plain differences.
    """
    rows = []
    keys = ["set", "ordinal", "issue_id"]
    for name, group in summary[summary.variant.isin([a, b])].groupby("set"):
        means = group.groupby(keys + ["variant"])[list(metrics)].mean().unstack("variant")
        block = []
        for metric in metrics:
            if metric in LOG_METRICS:
                diff = np.log(means[(metric, b)]) - np.log(means[(metric, a)])
            else:
                diff = means[(metric, b)] - means[(metric, a)]
            diff = diff.replace([np.inf, -np.inf], np.nan).dropna()
            if diff.empty:
                continue
            issue = diff.index.get_level_values("issue_id")
            est, low, high = cluster_bootstrap(diff.to_numpy(), issue, samples)
            per_stock = diff.groupby(issue).mean().to_numpy()
            better = LOWER_IS_BETTER.get(metric)
            log = metric in LOG_METRICS
            block.append(dict(set=name, metric=metric, scale="log ratio" if log else "difference",
                              comparison=f"{b} vs {a}", mean_difference=est, ci_low=low, ci_high=high,
                              ratio=float(np.exp(est)) if log else np.nan,
                              p_value=sign_permutation(per_stock, np.random.default_rng(1)),
                              stocks=len(per_stock), origins=len(diff),
                              favours=(None if better is None or est == 0 else
                                       (b if (est < 0) == better else a))))
        if block:
            adjusted = holm([r["p_value"] for r in block])
            for r, p in zip(block, adjusted):
                r["p_holm"] = float(p)
            rows += block
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- gate-event alignment

def _sum_columns():
    return ([f"sum_{p}" for p in PROBS], [f"win_{x.lower()}" for x in EXPERTS])


def stock_alignment_features(events):
    """Per stock: [gate sums at events (3x3), gated counts (3), winner counts (3x3), base sums (3), base n]."""
    sums, wins = _sum_columns()
    ev = events[events.event.isin(EXPERTS)]
    rows = {}
    for issue, group in ev.groupby("issue_id"):
        g = group.groupby("event")[sums + wins + ["gated"]].sum().reindex(list(EXPERTS)).fillna(0)
        rows[issue] = np.r_[g[sums].to_numpy().ravel(), g["gated"].to_numpy(), g[wins].to_numpy().ravel()]
    base = events[events.event.eq("ALL")].groupby("issue_id")[sums + ["n"]].sum()
    issues = sorted(set(rows) & set(base.index))
    if not issues:
        return np.zeros((0, 25)), issues
    return np.stack([np.r_[rows[i], base.loc[i].to_numpy()] for i in issues]), issues


def _row_mean(values):
    """Mean over the finite entries of each row; NaN for rows without any."""
    finite = np.isfinite(values)
    counts = finite.sum(1)
    return np.where(counts > 0, np.where(finite, values, 0).sum(1) / np.maximum(counts, 1), np.nan)


def alignment_from_features(total):
    """Alignment statistics from summed stock features; total may be (25,) or (B, 25)."""
    total = np.atleast_2d(total)
    s = total[:, :9].reshape(-1, 3, 3)
    gated = total[:, 9:12]
    w = total[:, 12:21].reshape(-1, 3, 3)
    base = total[:, 21:24] / np.maximum(total[:, 24:25], 1)
    # mean pi_k at events of type e; NaN where a type has no events in the (re)sample
    m = np.where(gated[:, :, None] > 0, s / np.maximum(gated[:, :, None], 1), np.nan)
    lift = m - base[:, None, :]
    diag_lift = _row_mean(np.diagonal(lift, axis1=1, axis2=2))
    recall = np.diagonal(w, axis1=1, axis2=2) / np.maximum(w.sum(2), 1)
    balanced_accuracy = _row_mean(np.where(w.sum(2) > 0, recall, np.nan))
    joint = w / np.maximum(w.sum((1, 2), keepdims=True), 1)
    pe, pw = joint.sum(2, keepdims=True), joint.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(np.where(joint > 0, joint * np.log(joint / (pe * pw)), 0), (1, 2))
        h = -np.nansum(np.where(pe > 0, pe * np.log(pe), 0), (1, 2))
        nmi = np.where(h > 0, mi / h, np.nan)
    return dict(mean_at_event=m, lift=lift, base=base, diag_lift=diag_lift,
                balanced_accuracy=balanced_accuracy, nmi=nmi, events=gated)


def alignment_summary(events, by=("set", "variant", "seed", "source"), samples=1000, seed=1):
    """One row per group: diagonal lift, balanced winner accuracy and normalised MI with stock-bootstrap CIs."""
    rows, matrices = [], {}
    rng = np.random.default_rng(seed)
    for keys, group in events.groupby(list(by)):
        features, issues = stock_alignment_features(group)
        if not len(issues):
            continue
        point = alignment_from_features(features.sum(0))
        counts = rng.multinomial(len(issues), np.full(len(issues), 1 / len(issues)), samples)
        boot = alignment_from_features(counts @ features)
        row = dict(zip(by, keys))
        for stat in ("diag_lift", "balanced_accuracy", "nmi"):
            row[stat] = float(point[stat][0])
            row[stat + "_low"], row[stat + "_high"] = np.nanquantile(boot[stat], [.025, .975])
        for k, expert in enumerate(EXPERTS):
            row[f"events_{expert}"] = int(point["events"][0, k])
            row[f"p_correct_{expert}"] = float(point["mean_at_event"][0, k, k])
            row[f"base_{expert}"] = float(point["base"][0, k])
        rows.append(row)
        matrices[keys] = point
    return pd.DataFrame(rows), matrices


def event_rates(events, by=("set", "variant", "source")):
    """Events per 100 steps by type (pooled), and base-2 JS distance of the level distribution vs real futures."""
    level_cols = [f"level_{i}" for i in range(len(RATIOS))]
    steps = events[events.event.eq("ALL")].groupby(list(by)).n.sum()
    counts = events[events.event.isin(EVENT_ROWS)].groupby(list(by) + ["event"])[["n"] + level_cols].sum()
    rows = []
    for (*keys, event), row in counts.iterrows():
        rows.append(dict(zip(by, keys), event=event, per_100=100 * row["n"] / steps.loc[tuple(keys)],
                         **{c: row[c] for c in level_cols}))
    rates = pd.DataFrame(rows)
    real = rates[rates.source.eq("real") & rates.variant.eq("real")].set_index(["set", "event"])
    js = []
    for r in rates[rates.source.eq("synthetic")].itertuples():
        if (r.set, r.event) in real.index:
            ref = real.loc[(r.set, r.event), level_cols].to_numpy(float)
            cur = np.array([getattr(r, c) for c in level_cols], float)
            if ref.sum() and cur.sum():
                js.append(dict(set=r.set, variant=r.variant, source=r.source, event=r.event,
                               js_distance=float(jensenshannon(cur / cur.sum(), ref / ref.sum(), base=2))))
    return rates, pd.DataFrame(js)


# ---------------------------------------------------------------- gate during training, on test events

def labelled_real_windows(sets, names=("out_of_time", "unseen_stocks")):
    """Every real 252-day window of the chosen test futures, plus the FSM events on them."""
    windows, events, offsets = [], [], 0
    for name in names:
        for origin in sets[name]:
            raw = np.lib.stride_tricks.sliding_window_view(np.r_[origin["history"][:-1], origin["future"]], 252)
            steps = len(origin["future"]) - 1
            for expert, level, _, decision in detect_events(scale(origin["future"], origin["history"])):
                if expert != "Timeout" and 1 <= decision <= steps:
                    events.append(dict(set=name, issue_id=origin["issue_id"], event=expert,
                                       row=offsets + decision - 1))
            windows.append(raw[:steps])
            offsets += steps
    frame = pd.DataFrame(events)
    owners = np.concatenate([[o["issue_id"]] * (len(o["future"]) - 1) for n in names for o in sets[n]])
    sets_of = np.concatenate([[n] * (len(o["future"]) - 1) for n in names for o in sets[n]])
    return dict(windows=np.concatenate(windows).astype(np.float32), events=frame, issue=owners, set=sets_of)


def epoch_alignment(runs, labelled, verbose=True):
    """Evaluate every epoch checkpoint's gate on the labelled real test windows."""
    rows = []
    for run in runs.itertuples():
        for checkpoint in run.epoch_checkpoints:
            epoch = int(Path(checkpoint).stem.split("=")[-1])
            p, _ = evaluate_windows(load_model(checkpoint), labelled["windows"])
            for name in np.unique(labelled["set"]):
                mask = labelled["set"] == name
                ev = labelled["events"][labelled["events"].set.eq(name)]
                table = pd.DataFrame(dict(issue_id=labelled["issue"][mask], event="ALL", n=1,
                                          **{f"sum_{q}": p[mask, k] for k, q in enumerate(PROBS)}))
                gated = pd.DataFrame(dict(issue_id=ev.issue_id.to_numpy(), event=ev.event.to_numpy(), gated=1,
                                          **{f"sum_{q}": p[ev.row.to_numpy(), k] for k, q in enumerate(PROBS)},
                                          **{f"win_{x.lower()}": (p[ev.row.to_numpy()].argmax(1) == k).astype(int)
                                             for k, x in enumerate(EXPERTS)}))
                summary, _ = alignment_summary(pd.concat([table, gated], ignore_index=True).assign(
                    set=name, variant=run.variant, seed=run.seed, source="real"), samples=200)
                for row in summary.to_dict("records"):
                    rows.append(dict(row, epoch=epoch, **{f"mean_{q}": float(p[mask, k].mean())
                                                         for k, q in enumerate(PROBS)}))
        if verbose:
            print(f"epoch alignment: {run.variant} seed {run.seed} done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- calendar view

def stock_timeline(index, sets, issue_id, test_set="out_of_time", seed=1):
    """Consecutive future segments of one stock: daily price, segment-fixed levels, events and real gates."""
    segments = sorted((o for o in sets[test_set] if o["issue_id"] == issue_id), key=lambda o: o["origin_date"])
    frames, levels, events = [], [], []
    for number, origin in enumerate(segments):
        last = number == len(segments) - 1
        keep = slice(None) if last else slice(0, -1)
        history = np.asarray(origin["history"], float)
        low, span = history.min(), max(np.ptp(history), 1e-8)
        frame = pd.DataFrame(dict(date=pd.to_datetime(origin["dates"][keep]), price=origin["future"][keep],
                                  segment=number))
        for row in index[(index.set == test_set) & (index.ordinal == origin["ordinal"]) & (index.seed == seed)
                         ].itertuples():
            gates = load(row.file)["real_gates"][keep]
            for k, q in enumerate(PROBS):
                frame[f"{row.variant}:{q}"] = gates[:, k]
        frames.append(frame)
        dates = pd.to_datetime(origin["dates"])
        levels.append(dict(start=dates[0], end=dates[-1], prices=low + RATIOS * span))
        for expert, level, entry, decision in detect_events(scale(origin["future"], history)):
            if expert != "Timeout":
                events.append(dict(date=dates[decision], entry_date=dates[entry], event=expert,
                                   price=float(origin["future"][decision]), level_price=float(low + RATIOS[level] * span)))
    return dict(frame=pd.concat(frames, ignore_index=True), levels=levels, events=pd.DataFrame(events))


def periodic_alignment(real_events, summary, freq="QE"):
    """Mean of (pi of the matching expert at d-1) minus its base rate, per calendar period of the event."""
    base_cols = {e: f"real_{p}" for e, p in zip(EXPERTS, PROBS)}
    base = summary.groupby(["set", "variant", "seed"])[list(base_cols.values())].mean()
    ev = real_events.copy()
    ev["date"] = pd.to_datetime(ev.decision_date)
    ev["p_correct"] = [getattr(r, PROBS[EXPERTS.index(r.event)]) for r in ev.itertuples()]
    ev["base"] = [base.loc[(r.set, r.variant, r.seed), base_cols[r.event]] for r in ev.itertuples()]
    ev["lift"] = ev.p_correct - ev.base
    ev["period"] = ev.date.dt.to_period(freq[0])
    out = []
    for (variant, period), group in ev.groupby(["variant", "period"]):
        mean, low, high = cluster_bootstrap(group.lift, group.issue_id, 500)
        out.append(dict(variant=variant, period=period.to_timestamp(), lift=mean, ci_low=low, ci_high=high,
                        events=len(group) / max(group.seed.nunique(), 1)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- level occupancy and scorecard

def position_histograms(index, sets, test_sets=("out_of_time", "unseen_stocks"), seed=1, count=100):
    """Density of history-scaled future prices, and of the signed distance to the nearest fixed level."""
    position_edges, distance_edges = np.linspace(-.6, 1.6, 111), np.linspace(-.12, .12, 49)
    origins = {(o["set"], o["ordinal"]): o for name in test_sets for o in sets[name]}
    values = {}

    def add(name, scaled):
        scaled = scaled[np.isfinite(scaled)]
        values.setdefault(name, []).append(scaled)

    for key, origin in origins.items():
        add("real", scale(origin["future"][1:], origin["history"]))
        for name, prices in reference_paths(origin, count).items():
            add(name, scale(prices[:, 1:], origin["history"]).ravel())
    rows = index[index.seed.eq(seed) & index.set.isin(test_sets)]
    for row in rows.itertuples():
        add(row.variant, scale(load(row.file)["prices"][:, 1:], origins[(row.set, row.ordinal)]["history"]).ravel())
    out = []
    for name, chunks in values.items():
        pos = np.concatenate(chunks)
        density, _ = np.histogram(pos, position_edges, density=True)
        out += [dict(variant=name, kind="position", center=c, density=d)
                for c, d in zip((position_edges[1:] + position_edges[:-1]) / 2, density)]
        inside = pos[(pos >= 0) & (pos <= 1)]
        distance = inside - RATIOS[np.abs(inside[:, None] - RATIOS).argmin(1)]
        density, _ = np.histogram(distance, distance_edges, density=True)
        out += [dict(variant=name, kind="distance", center=c, density=d)
                for c, d in zip((distance_edges[1:] + distance_edges[:-1]) / 2, density)]
    return pd.DataFrame(out)


def _fmt(mean, low, high, digits=3):
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]" if np.isfinite(mean) else "-"


def scorecard(runs, summary, alignment, js, test_sets=("out_of_time", "unseen_stocks"), samples=1000):
    """One table of the main numbers on held-out futures (median/mean with stock-bootstrap 95% CI)."""
    generators = [*runs.variant.unique(), "gbm", "vasicek"]
    frame = summary[summary.set.isin(test_sets)]
    rows = {}
    rows["validation loss_sde (mean over seeds)"] = {
        v: f"{runs[runs.variant.eq(v)].best_val_loss_sde.mean():.4f}" for v in runs.variant.unique()}
    for metric, label, statistic in [("crps", "CRPS, median over origins (lower = closer)", "median"),
                                     ("err_mean", "|synthetic mean - original|, median", "median"),
                                     ("cover90", "original inside 5-95% band (ideal 0.90)", "mean"),
                                     ("cover50", "original inside 25-75% band (ideal 0.50)", "mean"),
                                     ("valid_rate", "numerically valid synthetic paths", "mean")]:
        rows[label] = {}
        for g in generators:
            sub = frame[frame.variant.eq(g)]
            if metric in sub and sub[metric].notna().any():
                rows[label][g] = _fmt(*cluster_bootstrap(sub[metric], sub.issue_id, samples, statistic=statistic))
    pit = frame.assign(outside=(frame.pit_terminal < .05) | (frame.pit_terminal > .95))
    rows["day-100 original outside 5-95% (ideal 0.10)"] = {
        g: _fmt(*cluster_bootstrap(pit[pit.variant.eq(g)].outside.astype(float), pit[pit.variant.eq(g)].issue_id,
                                   samples)) for g in generators}
    if not js.empty:
        sub = js[js.set.isin(test_sets) & js.event.isin(EXPERTS)]
        rows["level-distribution JS vs original (mean over B/K/H)"] = {
            g: f"{sub[sub.variant.eq(g)].js_distance.mean():.3f}" for g in generators if sub.variant.eq(g).any()}
    for source, where in [("real", "original futures"), ("synthetic", "synthetic paths")]:
        sub = alignment[alignment.set.isin(test_sets) & alignment.source.eq(source)]
        for stat, label in [("diag_lift", "matching-expert lift"), ("balanced_accuracy", "winner = event (bal. acc.)"),
                            ("nmi", "MI(event; winner)/H(event)")]:
            key = f"gate {label} on {where}"
            rows[key] = {}
            for v, g in sub.groupby("variant"):
                rows[key][v] = " / ".join(f"{r[stat]:.3f}" for _, r in g.sort_values("set").iterrows())
    table = pd.DataFrame(rows).T
    return table[[g for g in generators if g in table.columns]]


SHOWCASE_WINDOWS = [
    ("in_sample", None, None, "inside the training period"),
    ("out_of_time", "2018-07-01", "2018-10-31", "running into the 2018 Q4 sell-off"),
    ("out_of_time", "2019-01-01", "2019-08-31", "calm 2019"),
    ("out_of_time", "2019-11-01", "2020-03-15", "running into the 2020 crash"),
    ("unseen_stocks", None, None, "a stock the generator never saw"),
    ("unseen_stocks", "2019-11-01", "2020-03-15", "unseen stock, 2020 crash"),
]


def pick_showcase(real_events, sets, windows=SHOWCASE_WINDOWS):
    """One origin per (test set, period): the one whose original future shows the most event types."""
    first = real_events[(real_events.variant == real_events.variant.iloc[0]) & (real_events.seed == real_events.seed.min())]
    counts = first.groupby(["set", "ordinal"]).event.agg(["nunique", "size"])
    chosen, used = [], set()
    for name, low, high, why in windows:
        candidates = [o for o in sets[name] if (low is None or low <= o["origin_date"] <= high)
                      and o["issue_id"] not in used]
        if not candidates:
            continue
        key = lambda o: (*(counts.loc[(name, o["ordinal"])] if (name, o["ordinal"]) in counts.index else (0, 0)),
                         -o["ordinal"])
        best = max(candidates, key=key)
        used.add(best["issue_id"])
        chosen.append(dict(set=name, ordinal=best["ordinal"], issue_id=best["issue_id"],
                           origin_date=best["origin_date"], why=why))
    return pd.DataFrame(chosen)
