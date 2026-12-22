"""Observational statistics; no model, label or sampling modifications."""
import numpy as np
import pandas as pd

from .artifacts import csv_chunks, read_csv
from scipy.spatial.distance import jensenshannon

from experiments.neural_SDE.fibonacci_state_detection import detect_fibonacci_interactions
from experiments.neural_SDE.gating_diagnostics.statistics import RATIOS, PROBS
from experiments.neural_SDE.gating_diagnostics.temporal_statistics import trajectory_metrics

EVENTS = {"pullback": "Bounce", "breakout": "Break", "hover": "Hover"}


def price_metrics(prices):
    p = np.asarray(prices, float)
    valid = np.isfinite(p).all() and (p > 0).all()
    if not valid:
        return {}
    r = np.diff(p) / p[:-1]
    def acf(values):
        if len(values) < 3 or np.std(values[:-1]) == 0 or np.std(values[1:]) == 0:
            return np.nan
        return float(np.corrcoef(values[:-1], values[1:])[0, 1])
    return dict(mean_return=float(r.mean()), return_volatility=float(r.std()),
                return_variance=float(r.var()), maximum_drawdown=float(np.max(1 - p / np.maximum.accumulate(p))),
                terminal_return=float(p[-1] / p[0] - 1), return_q01=float(np.quantile(r, .01)),
                return_q99=float(np.quantile(r, .99)), return_acf1=acf(r),
                abs_return_acf1=acf(np.abs(r)), squared_return_acf1=acf(r ** 2))


def measure_path(prices, history, identity, gates=None, diagnostics=True):
    prices, history = np.asarray(prices), np.asarray(history)
    low, scale = float(history.min()), max(float(np.ptp(history)), 1e-8)
    valid = bool(np.isfinite(prices).all() and (prices > 0).all())
    row = dict(identity, positive_finite=valid, **price_metrics(prices))
    events, dwell, gate_rows, semantic = [], [], [], []
    if not valid:
        return row, events, dwell, gate_rows, semantic
    normalized = (prices - low) / scale
    row["fixed_fib_distance"] = float(np.abs(normalized[1:, None] - RATIOS).min(1).mean())
    if not diagnostics:
        return row, events, dwell, gate_rows, semantic
    detected = detect_fibonacci_interactions(normalized, RATIOS)
    for event in detected:
        name = EVENTS.get(event["event_type"].value, "Timeout")
        level = int(np.abs(RATIOS - event["fib_level"]).argmin())
        events.append(dict(identity, event=name, level=level, entry=event["entry_index"],
                           output=event["output_index"], exit=event["exit_index"],
                           confirmation=event["confirmation_end_index"]))
        if gates is not None and name != "Timeout":
            step = event["output_index"] if name == "Hover" else event["exit_index"]
            for offset in range(-5, 6):
                t = step + offset
                if 0 <= t < len(gates):
                    semantic.append(dict(identity, event=name, offset=offset,
                                         **dict(zip(PROBS, gates[t]))))
    for event in ["Bounce", "Break", "Hover", "Timeout"]:
        row[event + "_per_100"] = 100 * sum(e["event"] == event for e in events) / (len(prices) - 1)
    row["no_event"] = int(not detected)
    if gates is not None and np.isfinite(gates).all():
        temporal, dwell, _ = trajectory_metrics(gates, identity)
        row.update(temporal)
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[history[:-1], prices], 252)
        minimum, span = windows.min(1), np.maximum(np.ptp(windows, axis=1), 1e-8)
        position = (windows[:, -1] - minimum) / span
        distances = position[:, None] - RATIOS
        nearest = np.abs(distances).argmin(1)
        distance = distances[np.arange(len(windows)), nearest]
        velocity = (windows[:, -1] - windows[:, -2]) / span
        # Synthetic timestep arrays already live in each NPZ. Avoid duplicating millions
        # of rows in memory: this observational geometry table is for real inputs.
        if identity.get("source") == "real":
            gate_rows = [dict(identity, step=t, distance=float(distance[t]), movement=float(velocity[t]),
                              level=int(nearest[t]), **dict(zip(PROBS, gates[t]))) for t in range(len(gates))]
    return row, events, dwell, gate_rows, semantic


def confusion_metrics(target, prediction):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (np.asarray(target, int), np.asarray(prediction, int)), 1)
    recall = np.divide(cm.diagonal(), cm.sum(1), out=np.full(3, np.nan), where=cm.sum(1) > 0)
    precision = np.divide(cm.diagonal(), cm.sum(0), out=np.zeros(3, float), where=cm.sum(0) > 0)
    f1 = np.divide(2 * precision * np.nan_to_num(recall), precision + np.nan_to_num(recall),
                   out=np.zeros(3), where=precision + np.nan_to_num(recall) > 0)
    return dict(accuracy=float(cm.trace() / cm.sum()), balanced_accuracy=float(np.nanmean(recall)),
                macro_f1=float(f1.mean())), cm


def interval(values, rng, samples):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    draws = values[rng.integers(len(values), size=(samples, len(values)))].mean(1)
    return tuple(np.quantile(draws, [.025, .975]))


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def sign_permutation(values, rng, samples=10000):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values) or np.all(values == 0):
        return 1.
    # Two-sided paired sign-flip test; no IID assumption for timesteps or MC paths.
    draws = (rng.choice([-1, 1], size=(samples, len(values))) * values).mean(1)
    return float((1 + (np.abs(draws) >= abs(values.mean())).sum()) / (samples + 1))


def comparison_baselines(cfg, variant):
    """Always compare to the original MoE and optionally to an ablation control."""
    control = cfg["variants"].get(variant, {}).get("comparison_baseline", "baseline")
    return ("baseline",) if control == "baseline" else ("baseline", control)


def event_gate_summary(root, cfg):
    """Compare gate weights one step before detected outcomes, within stocks."""
    keys = ["variant", "generator_seed", "horizon", "source", "issue_id", "event"]
    parts = []
    try:
        for chunk in csv_chunks(root, "event_gate_alignment.csv", usecols=[*keys, "offset", *PROBS],
                                dtype={"issue_id": str}):
            events = chunk[chunk.offset.eq(-1)].dropna(subset=list(PROBS)).copy()
            if not events.empty:
                events["events"] = 1
                parts.append(events.groupby(keys)[[*PROBS, "events"]].sum())
    except (FileNotFoundError, KeyError, pd.errors.EmptyDataError):
        # Older artifacts may lack event-aligned gates.
        return pd.DataFrame()
    if not parts:
        return pd.DataFrame()
    totals = pd.concat(parts).groupby(level=keys).sum().reset_index()
    means = totals.copy()
    means[list(PROBS)] = means[list(PROBS)].div(means.events, axis=0)
    rng = np.random.default_rng(cfg["cohort_seed"])
    rows = []
    event_names = list(EVENTS.values())
    for (variant, horizon, source), group in means.groupby(["variant", "horizon", "source"]):
        for event, gate in zip(event_names, PROBS):
            current = group[group.event == event]
            if current.empty:
                continue
            averages = current.groupby("issue_id")[list(PROBS)].mean().mean()
            pivot = group.pivot(index=["issue_id", "generator_seed"], columns="event", values=gate)
            pivot = pivot.reindex(columns=event_names)
            contrast = (pivot[event] - pivot.drop(columns=event).mean(axis=1, skipna=False)).groupby("issue_id").mean()
            contrast = contrast.dropna()
            lo, hi = interval(contrast, rng, cfg["bootstrap_samples"])
            rows.append(dict(variant=variant, horizon=horizon, source=source, event=event,
                             events=int(current.events.sum()), stocks=current.issue_id.nunique(), **averages.to_dict(),
                             contrast_stocks=len(contrast), matching_gate_lift=contrast.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def build_tables(root, cfg):
    """Tables 1-3, financial fidelity, paired tests, coverage and loss decomposition."""
    rng = np.random.default_rng(cfg["cohort_seed"])
    # Avoid loading dozens of per-state columns when financial cohorts contain millions of paths.
    metric_header = read_csv(root, "path_metrics.csv", nrows=0).columns
    events = read_csv(root, "events.csv", dtype={"issue_id": str})
    quality_columns = ["mean_return", "return_volatility", "return_variance", "maximum_drawdown",
                       "terminal_return", "return_q01", "return_q99", "return_acf1", "abs_return_acf1",
                       "squared_return_acf1", "fixed_fib_distance", "Bounce_per_100", "Break_per_100",
                       "Hover_per_100", "Timeout_per_100", "no_event", "switches_per_100", "soft_change_mean",
                       "entropy", "ambiguous_fraction", *PROBS, *[p + "_winner_share" for p in PROBS]]
    quality_columns = [c for c in quality_columns if c in metric_header]
    keys = ["variant", "generator_seed", "horizon", "issue_id", "origin_date", "source"]
    metrics = read_csv(root, "path_metrics.csv", dtype={"issue_id": str},
                          usecols=[c for c in [*keys, "positive_finite", "diagnostic_origin", *quality_columns] if c in metric_header])
    origins = metrics.groupby(keys, as_index=False)[quality_columns].mean()
    origins.to_csv(root / "origin_metrics.csv", index=False)
    real = origins[origins.source == "real"].drop(columns="source")
    synth = origins[origins.source == "synthetic"].drop(columns="source")
    paired = synth.merge(real, on=keys[:-1], suffixes=("_synthetic", "_real"), validate="one_to_one")
    errors = []
    for r in paired.to_dict("records"):
        for metric in quality_columns:
            a, b = r[metric + "_synthetic"], r[metric + "_real"]
            if not np.isfinite(a) or not np.isfinite(b):
                continue
            errors.append({**{k: r[k] for k in keys[:-1]}, "metric": metric,
                           "real": b, "synthetic": a, "gap": a - b, "absolute_error": abs(a - b)})
    errors = pd.DataFrame(errors)
    errors.to_csv(root / "origin_errors.csv", index=False)
    stocks = errors.groupby(["variant", "generator_seed", "horizon", "issue_id", "metric"], as_index=False)[
        ["real", "synthetic", "gap", "absolute_error"]].mean()
    stocks.to_csv(root / "stock_metrics.csv", index=False)
    origin_groups = errors.groupby(["variant", "horizon", "metric"])
    origin_keys = ["generator_seed", "issue_id", "origin_date"]
    summary, comparisons = [], []
    for (variant, horizon, metric), group in stocks.groupby(["variant", "horizon", "metric"]):
        # Average seed replicates before stock-cluster intervals; seed variation saved separately.
        bystock = group.groupby("issue_id")[["real", "synthetic", "gap", "absolute_error"]].mean()
        lo, hi = interval(bystock.absolute_error, rng, cfg["bootstrap_samples"])
        summary.append(dict(variant=variant, horizon=horizon, metric=metric, stocks=len(bystock),
                            real=bystock.real.mean(), synthetic=bystock.synthetic.mean(),
                            absolute_error=bystock.absolute_error.mean(), low=lo, high=hi,
                            generator_seed_std=group.groupby("generator_seed").absolute_error.mean().std(ddof=0)))
        if variant in ("baseline", "Vasicek"):
            continue
        variant_errors = origin_groups.get_group((variant, horizon, metric))
        for control in comparison_baselines(cfg, variant):
            control_key = (control, horizon, metric)
            if control_key not in origin_groups.groups:
                continue
            baseline_errors = origin_groups.get_group(control_key)[[*origin_keys, "absolute_error"]]
            both = variant_errors.merge(baseline_errors, on=origin_keys, suffixes=("", "_baseline"),
                                        validate="one_to_one")
            seed_deltas = (both.absolute_error_baseline - both.absolute_error).groupby(
                [both.issue_id, both.generator_seed]).mean()
            delta = seed_deltas.groupby(level="issue_id").mean()
            if len(delta):
                lo, hi = interval(delta, rng, cfg["bootstrap_samples"])
                comparisons.append(dict(variant=variant, compared_to=control, horizon=horizon, metric=metric,
                                        stocks=len(delta), baseline_minus_variant_error=delta.mean(), low=lo, high=hi,
                                        p_value=sign_permutation(delta, rng)))
    pd.DataFrame(summary).to_csv(root / "quality_summary.csv", index=False)
    comparisons = pd.DataFrame(comparisons)
    if len(comparisons):
        comparisons["p_holm"] = holm(comparisons.p_value)
    comparisons.to_csv(root / "paired_quality_tests.csv", index=False)
    semantics = event_gate_summary(root, cfg)
    if not semantics.empty:
        semantics.to_csv(root / "gate_event_summary.csv", index=False)
    table1 = []
    table1_metrics = metrics[metrics.diagnostic_origin] if "diagnostic_origin" in metrics else metrics
    for (variant, seed, horizon), cohort in table1_metrics.groupby(["variant", "generator_seed", "horizon"]):
        ev = events[(events.variant == variant) & (events.generator_seed == seed) & (events.horizon == horizon)]
        # Each origin contributes one real future and the average of all numerically valid MC paths.
        counts = cohort[cohort.positive_finite].groupby(["issue_id", "origin_date", "source"]).size()
        for event in EVENTS.values():
            e = ev[ev.event == event].copy()
            hist = {}
            for source in ["real", "synthetic"]:
                g = e[e.source == source].copy()
                if len(g):
                    g["weight"] = [1 / counts.loc[(iid, date, source)] for iid, date in zip(g.issue_id, g.origin_date)]
                    hist[source] = g.groupby(["issue_id", "level"]).weight.sum().unstack(fill_value=0).reindex(
                        index=sorted(cohort.issue_id.unique()), columns=range(7), fill_value=0).to_numpy()
                else:
                    hist[source] = np.zeros((cohort.issue_id.nunique(), 7))
            def distance(a, b):
                return float(jensenshannon(a, b, base=2)) if a.sum() > 0 and b.sum() > 0 else np.nan
            value = distance(hist["real"].sum(0), hist["synthetic"].sum(0))
            draws = []
            if len(hist["real"]) >= 2:
                for _ in range(cfg["bootstrap_samples"]):
                    take = rng.integers(len(hist["real"]), size=len(hist["real"]))
                    draws.append(distance(hist["real"][take].sum(0), hist["synthetic"][take].sum(0)))
            draws = np.asarray(draws)
            draws = draws[np.isfinite(draws)]
            lo, hi = np.quantile(draws, [.025, .975]) if len(draws) else (np.nan, np.nan)
            table1.append(dict(variant=variant, generator_seed=seed, horizon=horizon, event=event,
                               js_distance=value, low=lo, high=hi,
                               real_weighted_events=hist["real"].sum(), synthetic_weighted_events=hist["synthetic"].sum()))
    table1 = pd.DataFrame(table1)
    table1.to_csv(root / "table1_fibonacci_js.csv", index=False)
    table1.groupby(["variant", "horizon", "event"]).js_distance.agg(["mean", "std", "count"]).reset_index().to_csv(
        root / "table1_fibonacci_js_summary.csv", index=False)
    components = []
    for variant in cfg["variants"]:
        for seed in cfg["generator_seeds"]:
            loss = read_csv(root, f"{variant}/seed_{seed}/loss_history.csv")
            loss.insert(0, "generator_seed", seed)
            loss.insert(0, "variant", variant)
            components.append(loss)
    pd.concat(components, ignore_index=True).to_csv(root / "loss_components.csv", index=False)
    runs = read_csv(root, "classifier_runs.csv")
    group = ["variant", "synthetic_share"]
    percent = runs.copy()
    score_columns = ["train_accuracy", "accuracy", "balanced_accuracy", "macro_f1"]
    percent[score_columns] *= 100
    table2 = percent.groupby(group)[score_columns].agg(["mean", "std", "count"])
    table2.columns = ["_".join(c) for c in table2.columns]
    table2.reset_index().to_csv(root / "table2_classification.csv", index=False)
    confusion = read_csv(root, "classifier_confusions.csv")
    table3 = confusion.groupby(group + ["actual", "predicted"]).percent.agg(["mean", "std", "count"]).reset_index()
    table3.to_csv(root / "table3_confusion.csv", index=False)
    # Paired classifier seeds: average generator replicates, keeping classifier repeats distinct.
    meanruns = runs.groupby(group + ["classifier_seed"], as_index=False).accuracy.mean()
    classifier_tests = []
    for (variant, share), g in meanruns.groupby(group):
        if variant in ("baseline", "real_only"):
            continue
        for control in comparison_baselines(cfg, variant):
            base = meanruns[(meanruns.variant == control) & (meanruns.synthetic_share == share)]
            pair = g.merge(base, on="classifier_seed", suffixes=("", "_baseline"))
            delta = pair.accuracy - pair.accuracy_baseline
            if len(delta):
                lo, hi = interval(delta, rng, cfg["bootstrap_samples"])
                classifier_tests.append(dict(variant=variant, compared_to=control, synthetic_share=share,
                                             repeats=len(delta), accuracy_gain=delta.mean(), low=lo, high=hi,
                                             p_value=sign_permutation(delta, rng)))
    classifier_tests = pd.DataFrame(classifier_tests)
    if len(classifier_tests):
        classifier_tests["p_holm"] = holm(classifier_tests.p_value)
    classifier_tests.to_csv(root / "paired_classifier_tests.csv", index=False)
