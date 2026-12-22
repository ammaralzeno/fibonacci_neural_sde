"""Training data and test origins, built with the end-to-end helpers so the cohort matches the paper profile."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Subset

from experiments.neural_SDE.end_to_end.data import load_input, origins, sde_dataset, select_cohorts
from .config import OUTPUT_ROOT, SET_LABELS

_DATA_KEYS = ("data_path", "protocol", "cohort_scope", "classifier_num_stocks", "cohort_seed", "start",
              "train_end", "validation_end", "test_end", "horizons", "issue_ids", "num_stocks")


@dataclass
class Prepared:
    cfg: dict
    frame: pd.DataFrame          # IssueId, Date, ClAdjLoc for every eligible stock (generator + test cohorts)
    cohorts: dict                # generator / classifier_* stock lists
    train: Subset                # generator training windows
    validation: Subset           # generator validation windows (random 20%, overlapping the training windows)
    membership: pd.DataFrame     # one row per window: split, issue_id, window_end, target_date


def _cache_dir(cfg):
    key = json.dumps({k: cfg.get(k) for k in _DATA_KEYS if k != "num_stocks"}, sort_keys=True, default=str)
    return OUTPUT_ROOT / "_data" / hashlib.sha256(key.encode()).hexdigest()[:12]


def prepare_data(s):
    """Load (cached) prices, select the deterministic stock cohorts and build the generator split."""
    cfg = s["experiment"]
    cache = _cache_dir(cfg)
    prices, ids_path = cache / "input_prices.parquet", cache / "eligible_ids.json"
    if prices.exists() and ids_path.exists():
        frame, ids = pd.read_parquet(prices), json.loads(ids_path.read_text())
    else:
        frame, ids, _ = load_input(cfg)  # reads the 278 MB price file once (about a minute)
        cache.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(prices, index=False)
        ids_path.write_text(json.dumps(ids))
    frame = frame.assign(IssueId=frame.IssueId.astype(str), Date=pd.to_datetime(frame.Date))
    cohorts = select_cohorts(frame, ids, cfg)
    generator_frame = frame[frame.IssueId.isin(cohorts["generator"])]
    train, validation, membership = sde_dataset(generator_frame, cohorts["generator"], cfg)
    ds = train.dataset
    membership = membership.assign(
        issue_id=np.asarray(ds.issue_ids)[membership.dataset_index].astype(str),
        window_end=pd.to_datetime(np.asarray(ds.test_dates)[membership.dataset_index].astype(str)),
        target_date=pd.to_datetime(membership.target_date))
    return Prepared(cfg, frame, cohorts, train, validation, membership)


def unseen_stocks(prep, count):
    pool = sorted(set(prep.cohorts["classifier_test"]) - set(prep.cohorts["generator"]))
    rng = np.random.default_rng(prep.cfg["cohort_seed"])
    return sorted(rng.choice(pool, min(count, len(pool)), replace=False).tolist())


def build_test_sets(prep, s):
    """Three origin sets with non-overlapping 100-day futures (each origin = last day of its 252-day history).

    in_sample      training stocks, futures inside the training period (2016-2017): in-sample in time
    out_of_time    training stocks, futures 2018-01 .. 2020-12: consecutive segments, never seen in training
    unseen_stocks  stocks the generator never saw, same 2018-2020 futures
    """
    cfg, horizon = prep.cfg, s["horizon"]
    base = dict(cfg, allow_overlapping_origins=False, horizons=[horizon])
    in_cfg = dict(base, statistics_period="train", financial_origins_per_stock=s["in_sample_origins_per_stock"])
    out_cfg = dict(base, financial_origins_per_stock=None, test_origins_per_stock=s["test_origins_per_stock"])
    generator = prep.frame[prep.frame.IssueId.isin(prep.cohorts["generator"])]
    unseen = prep.frame[prep.frame.IssueId.isin(unseen_stocks(prep, s["unseen_stocks"]))]
    sets = {"in_sample": origins(generator, in_cfg, "statistics", horizon),
            "out_of_time": origins(generator, out_cfg, "test", horizon),
            "unseen_stocks": origins(unseen, out_cfg, "test", horizon)}
    for name, cohort in sets.items():
        for ordinal, origin in enumerate(cohort):
            origin.update(set=name, ordinal=ordinal)
    return sets


def origin_table(sets):
    rows = [dict(set=o["set"], ordinal=o["ordinal"], issue_id=o["issue_id"], origin_date=o["origin_date"],
                 future_end=str(o["dates"][-1]), year=int(str(o["dates"][len(o["dates"]) // 2])[:4]))
            for cohort in sets.values() for o in cohort]
    return pd.DataFrame(rows)


def describe_training_data(prep):
    """Key facts about the generator's training data, plus one row per training stock."""
    m, cfg = prep.membership, prep.cfg
    facts = pd.DataFrame([
        ("Price series", "ClAdjLoc (adjusted close, local currency), Data/data-20250505/security_data.txt"),
        ("Generator stocks", f"{len(prep.cohorts['generator'])} US stocks (cohort seed {cfg['cohort_seed']})"),
        ("Price period used", f"{cfg['start']} .. {cfg['validation_end']}"),
        ("Input window", "252 trading days, min-max scaled per window; target = next day's price"),
        ("Window ends", f"{m.window_end.min().date()} .. {m.window_end.max().date()} (stride 1, overlapping)"),
        ("Training windows", f"{(m.split == 'train').sum():,}"),
        ("Validation windows", f"{(m.split == 'validation').sum():,}"),
        ("Split", f"random {cfg['generator_train_fraction']:.0%}/{1 - cfg['generator_train_fraction']:.0%} "
                  "over windows (paper protocol): validation shares stocks and dates with training"),
        ("Checkpoint selection", "lowest validation loss_sde (Gaussian NLL without the gate reward)"),
    ], columns=["item", "value"])
    per_stock = (m.groupby(["issue_id", "split"]).size().unstack(fill_value=0)
                 .join(m.groupby("issue_id").window_end.agg(first_window_end="min", last_window_end="max")))
    return facts, per_stock.reset_index()


def describe_test_sets(sets, prep):
    generator = set(prep.cohorts["generator"])
    rows = []
    for name, cohort in sets.items():
        ids = {o["issue_id"] for o in cohort}
        origin_dates = sorted(o["origin_date"] for o in cohort)
        ends = sorted(str(o["dates"][-1]) for o in cohort)
        rows.append(dict(
            test_set=name, description=SET_LABELS[name], stocks=len(ids), origins=len(cohort),
            origins_per_stock=round(len(cohort) / max(len(ids), 1), 1),
            first_origin=origin_dates[0], last_origin=origin_dates[-1], last_future_day=ends[-1],
            stocks_seen_in_training=len(ids & generator),
            future_seen_in_training=(name == "in_sample")))
    return pd.DataFrame(rows)
