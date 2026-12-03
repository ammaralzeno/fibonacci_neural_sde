"""Shared input cohorts; labels and normalization delegate to existing datasets."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.utils.data import Subset, ConcatDataset

from amgm.data.neural_SDE import NeuralSDEDataset
from amgm.data.linear_trend import LinearTrendDataset


def load_input(cfg):
    path = Path(cfg["data_path"]).resolve()
    ids = list(map(str, cfg["issue_ids"]))
    paper = cfg.get("protocol") == "paper_comparable"
    if not ids and not paper:
        universe = pd.read_csv(cfg["universe_path"], sep=None, engine="python",
                               usecols=["IssueId"], dtype={"IssueId": str})
        choices = sorted(universe.IssueId.dropna().unique())
        rng = np.random.default_rng(cfg["cohort_seed"])
        ids = rng.choice(choices, min(len(choices), cfg["num_stocks"] * 8), replace=False).tolist()
    chunks = []
    with path.open(encoding="utf-8") as stream:
        sep = "\t" if "\t" in stream.readline() else ","
    for chunk in pd.read_csv(path, sep=sep, usecols=["IssueId", "Date", "ClAdjLoc"],
                             dtype={"IssueId": str}, chunksize=250000):
        mask = chunk.Date.between(cfg["start"], cfg["test_end"])
        if ids:
            mask &= chunk.IssueId.isin(ids)
        chunks.append(chunk[mask])
    frame = pd.concat(chunks, ignore_index=True).sort_values(["IssueId", "Date"])
    frame.Date = pd.to_datetime(frame.Date)
    frame.ClAdjLoc = pd.to_numeric(frame.ClAdjLoc, errors="coerce")
    if not ids:
        # Paper/all profiles sample actual available securities, rather than a broader external universe.
        ids = np.random.default_rng(cfg["cohort_seed"]).permutation(sorted(frame.IssueId.unique())).tolist()
    excluded, eligible = [], []
    groups = {iid: g for iid, g in frame.groupby("IssueId", sort=False)}
    for iid in ids:
        g = groups.get(iid, frame.iloc[:0])
        reason = ""
        if g.empty or g.Date.duplicated().any() or not np.isfinite(g.ClAdjLoc).all() or (g.ClAdjLoc <= 0).any():
            reason = "missing, duplicated, nonfinite or nonpositive input"
        elif (g.Date <= cfg["train_end"]).sum() < (27 if paper else 253 + min(cfg["horizons"])):
            reason = "insufficient training history and complete generation horizon"
        elif not paper and ((g.Date > cfg["train_end"]) & (g.Date <= cfg["validation_end"])).sum() < 27:
            reason = "insufficient validation observations"
        elif (g.Date > cfg["validation_end"]).sum() < min(cfg["horizons"]) + 1:
            reason = "insufficient test observations"
        if reason:
            excluded.append(dict(issue_id=iid, reason=reason))
        else:
            eligible.append(iid)
    requested = (cfg.get("classifier_num_stocks") or cfg["num_stocks"]) if paper else cfg["num_stocks"]
    selected = sorted(eligible if cfg.get("cohort_scope") == "all" else eligible[:requested])
    if not selected or (cfg.get("cohort_scope") != "all" and len(selected) < requested):
        raise ValueError(f"Only {len(selected)} eligible stocks; requested {requested}. "
                         "Choose issue_ids/num_stocks/date boundaries with adequate data.")
    return frame[frame.IssueId.isin(selected)].reset_index(drop=True), selected, pd.DataFrame(excluded)


def select_cohorts(frame, ids, cfg):
    """Keep generator selection separate from the much larger downstream cohort."""
    if cfg.get("protocol") != "paper_comparable":
        return dict(generator=ids, classifier_train=ids, classifier_validation=ids, classifier_test=ids)
    shuffled = np.random.default_rng(cfg["cohort_seed"]).permutation(ids).tolist()
    nval = max(1, int(round(len(ids) * cfg["classifier_validation_stock_fraction"])))
    validation, training = sorted(shuffled[:nval]), sorted(shuffled[nval:])
    if not training:
        raise ValueError("Classifier stock holdout leaves no training securities")
    # Enough distinct historical origins for the PDF's 10,000-window financial evaluation.
    needed = 252 + min(cfg["horizons"]) + (cfg.get("financial_origins_per_stock") or 1) - 1
    available = frame[frame.Date <= cfg["train_end"]].groupby("IssueId").size()
    candidates = [iid for iid in training if available.get(iid, 0) >= needed]
    if cfg.get("financial_origins_per_stock"):
        usable = []
        for iid, group in frame[(frame.IssueId.isin(candidates)) & (frame.Date <= cfg["train_end"])].groupby("IssueId"):
            prices = group.ClAdjLoc.reset_index(drop=True)
            span = prices.rolling(252).max() - prices.rolling(252).min()
            count = int((span.iloc[251:len(prices)-min(cfg["horizons"])] >= 1e-8).sum())
            if count >= cfg["financial_origins_per_stock"]:
                usable.append(iid)
        candidates = sorted(usable)
    candidates = np.random.default_rng(cfg["cohort_seed"]).permutation(candidates).tolist()
    if cfg.get("generator_scope") == "all_training":
        generator = sorted(candidates)
    else:
        generator = sorted(candidates[:cfg["num_stocks"]])
        if len(generator) < cfg["num_stocks"]:
            raise ValueError(f"Only {len(generator)} stocks have {needed} historical observations for generator evaluation")
    if not generator:
        raise ValueError("No eligible generator stocks")
    return dict(generator=generator, classifier_train=training, classifier_validation=validation,
                classifier_test=sorted(ids))


def sde_dataset(frame, ids, cfg):
    ds = NeuralSDEDataset(issue_ids=ids, num_iids=len(ids), start_date=cfg["start"],
                          end_date=cfg["validation_end"], lookback_window=252,
                          max_windows_per_issue=None, uploaded_df=pl.from_pandas(frame), rng_seed=cfg["cohort_seed"])
    # test_dates is the last input date, not the next-price target date.
    next_dates = {}
    for iid, g in frame.groupby("IssueId", sort=True):
        dates = g.Date.dt.strftime("%Y-%m-%d").tolist()
        next_dates.update({(iid, a): b for a, b in zip(dates[:-1], dates[1:])})
    targets = np.array([next_dates[(iid, str(date))] for iid, date in zip(ds.issue_ids, ds.test_dates)])
    if cfg.get("protocol") == "paper_comparable":
        permutation = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg["cohort_seed"])).numpy()
        cut = int(len(ds) * cfg["generator_train_fraction"])
        train, validation = permutation[:cut], permutation[cut:]
    else:
        train = np.flatnonzero(targets <= cfg["train_end"])
        validation = np.flatnonzero((targets > cfg["train_end"]) & (targets <= cfg["validation_end"]))
    if not len(train) or not len(validation):
        raise ValueError("Empty chronological SDE split")
    membership = pd.DataFrame(dict(dataset_index=np.r_[train, validation],
                                   split=["train"] * len(train) + ["validation"] * len(validation),
                                   target_date=targets[np.r_[train, validation]]))
    return Subset(ds, train.tolist()), Subset(ds, validation.tolist()), membership


def origins(frame, cfg, split, horizon):
    historical = split == "train" or (split == "statistics" and cfg.get("statistics_period") == "train")
    low, high = ((cfg["start"], cfg["train_end"]) if historical else
                 (cfg["validation_end"], cfg["test_end"]))
    limit = cfg["training_origins_per_stock"] if split == "train" else (
        cfg.get("financial_origins_per_stock") or cfg["test_origins_per_stock"])
    result = []
    for iid, g in frame.groupby("IssueId", sort=True):
        g = g.reset_index(drop=True)
        possible = [i for i in range(251, len(g) - horizon)
                    if str(g.Date.iloc[i].date()) > low and str(g.Date.iloc[i + horizon].date()) <= high
                    and (historical or str(g.Date.iloc[i + 1].date()) > low)]
        # Disjoint test futures; histories may legitimately overlap older observations.
        if split != "train" and not cfg.get("allow_overlapping_origins", False):
            spaced = []
            for i in possible:
                if not spaced or i >= spaced[-1] + horizon:
                    spaced.append(i)
            possible = spaced
        if len(possible) > limit:
            if cfg.get("protocol") == "paper_comparable":
                token = f"{cfg['cohort_seed']}|{iid}|{split}|{horizon}".encode()
                seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
                # Exclude flat contexts before sampling, ensuring the requested budget is real.
                values = g.ClAdjLoc.to_numpy()
                possible = [i for i in possible if np.ptp(values[i-251:i+1]) >= 1e-8]
                if len(possible) < limit:
                    raise ValueError(f"Stock {iid} has only {len(possible)} usable origins; requested {limit}")
                possible = sorted(np.random.default_rng(seed).choice(possible, limit, replace=False).tolist())
            else:
                possible = [possible[j] for j in np.linspace(0, len(possible) - 1, limit, dtype=int)]
        for i in possible:
            history = g.ClAdjLoc.iloc[i - 251:i + 1].to_numpy(np.float32)
            if np.ptp(history) < 1e-8:
                continue
            result.append(dict(issue_id=iid, origin_date=str(g.Date.iloc[i].date()), horizon=horizon,
                               history=history, future=g.ClAdjLoc.iloc[i:i + horizon + 1].to_numpy(np.float32),
                               dates=g.Date.iloc[i:i + horizon + 1].dt.strftime("%Y-%m-%d").to_numpy()))
    if not result:
        raise ValueError(f"No complete {split} origins for horizon {horizon}")
    return result


def classifier_dataset(frame, ids, cfg, split):
    boundaries = {"train": (cfg["start"], cfg["train_end"]),
                  "validation": (cfg["train_end"], cfg["validation_end"]),
                  "test": (cfg["validation_end"], cfg["test_end"])}
    start, end = boundaries[split]
    if cfg.get("protocol") == "paper_comparable" and split == "validation":
        # The PDF omits this choice: reserve separate stocks in the pre-test period.
        start, end = cfg["start"], cfg["train_end"]
    # Existing dataset constructs all 21+5 observations entirely inside the supplied interval.
    return LinearTrendDataset(split="train", issue_ids=ids, start_date=start,
                              end_date_train=end, end_date_test=end, window_size_train=21,
                              window_size_test=5, task_type="classification", label_variable="label_class",
                              time_bar="daily", trend_value_col="ClAdjLoc", feature_names=["ClAdjLoc"],
                              normalization={"ClAdjLoc": "sample_minmax"},
                              balancing="smallest" if split != "train" else None,
                              uploaded_df=pl.from_pandas(frame))


def balanced_training(real, synthetic, share, total, seed):
    """Same fixed-size per-class real/synthetic sampling rule as train_classification."""
    real_seed, synthetic_seed, order_seed = np.random.SeedSequence(seed).spawn(3)
    real_rng, synthetic_rng = np.random.default_rng(real_seed), np.random.default_rng(synthetic_seed)
    per_class = total // 3
    ns = int(round(per_class * share))
    nr = per_class - ns
    selected = []
    for label in range(3):
        ri = np.flatnonzero(real.targets.reshape(-1) == label)
        si = np.flatnonzero(synthetic.targets.reshape(-1) == label) if synthetic is not None else np.array([], int)
        if len(ri) < nr or len(si) < ns:
            raise ValueError(f"Insufficient class {label}: real {len(ri)}/{nr}, synthetic {len(si)}/{ns}. "
                             "Generate more training paths or explicitly lower classifier_samples.")
        selected.extend(real_rng.choice(ri, nr, replace=False).tolist())
        selected.extend((len(real) + synthetic_rng.choice(si, ns, replace=False)).tolist())
    np.random.default_rng(order_seed).shuffle(selected)
    joined = ConcatDataset([real, synthetic]) if synthetic is not None else real
    return Subset(joined, selected)
