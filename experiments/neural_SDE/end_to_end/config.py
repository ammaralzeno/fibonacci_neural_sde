"""Experiment settings, kept separate from model and classifier logic."""
from copy import deepcopy


REGIONAL_VARIANCE = {
    "gate_reg_mode": "regional_variance", "entropy_beta": 7.,
    "entropy_beta_min": 1.5, "expert_balance_lambda": 2.,
    "gate_temperature_max": 5., "gate_temperature_min": .5,
    "gate_temperature_decay_steps": 800,
}

GATE_INPUT_VARIANTS = {
    "baseline_gate_features": {"model_cfg.gate_inputs": "features"},
    "regional_variance_gate_features": {
        **REGIONAL_VARIANCE, "comparison_baseline": "regional_variance", "model_cfg.gate_inputs": "features",
    },
    "regional_variance_vol_only": {
        **REGIONAL_VARIANCE, "comparison_baseline": "regional_variance", "model_cfg.gate_inputs": "features",
        "model_cfg.gate_feature_set": "vol_only",
    },
    "regional_variance_h_plus_features": {
        **REGIONAL_VARIANCE, "comparison_baseline": "regional_variance", "model_cfg.gate_inputs": "h+features",
    },
}


DEFAULTS = {
    "paper_reference_run": None,
    "protocol": "chronological", "cohort_scope": "sample", "classifier_num_stocks": None,
    "generator_scope": "sample", "classifier_validation_stock_fraction": .2,
    "generator_train_fraction": .8, "statistics_period": "test",
    "financial_origins_per_stock": None, "allow_overlapping_origins": False,
    "data_path": "Data/data-20250505/security_data.txt",
    "universe_path": "Data/data-20250505/security_universe.txt",
    "issue_ids": [], "num_stocks": 50, "cohort_seed": 1,
    "start": "2014-12-31", "train_end": "2016-12-31",
    "validation_end": "2017-12-31", "test_end": "2020-12-31",
    "generator_seeds": [1, 2, 3], "classifier_seeds": list(range(1, 11)),
    "generator_epochs": 20, "classifier_epochs": 10,
    "hidden_sizes": [64, 32], "batch_size": 256, "threads": 4,
    "horizons": [100, 252, 504], "paths_per_origin": 20,
    "training_origins_per_stock": 20, "test_origins_per_stock": 10,
    "synthetic_shares": [0, .25, .5, .75, 1],
    "classifier_samples": 21000, "bootstrap_samples": 1000,
    "variants": {
        "baseline": {},
        "adaptive_entropy": {"gate_reg_mode": "adaptive_entropy"},
        "temperature": {"gate_temperature_max": 5., "gate_temperature_min": .5,
                        "gate_temperature_decay_steps": 800},
        "regional_variance": REGIONAL_VARIANCE,
        "mutual_info": {"gate_reg_mode": "mutual_info", "expert_balance_lambda": .1},
        **GATE_INPUT_VARIANTS,
        "MLP": {"architecture": "MLP"},
        "PatchTST": {"architecture": "PatchTST"},
    },
}


def configuration(overrides=None, smoke=False, profile="chronological"):
    cfg = deepcopy(DEFAULTS)
    if profile not in ("chronological", "paper", "all"):
        raise ValueError(f"Unknown profile: {profile}")
    if profile in ("paper", "all"):
        cfg.update(protocol="paper_comparable", cohort_scope="all" if profile == "all" else "sample",
                   classifier_num_stocks=500, generator_scope="all_training" if profile == "all" else "sample",
                   train_end="2017-12-31", validation_end="2017-12-31", classifier_samples=60000,
                   generator_seeds=[1], horizons=[100], financial_origins_per_stock=200,
                   test_origins_per_stock=10, statistics_period="train", allow_overlapping_origins=True)
    if smoke and profile != "chronological":
        raise ValueError("Use --smoke without --profile; use explicit JSON overrides for small paper-profile tests")
    if smoke:
        cfg.update(num_stocks=2, issue_ids=["00100401", "00118601"],
                   generator_seeds=[1], classifier_seeds=[1], generator_epochs=20,
                   classifier_epochs=1, horizons=[32], paths_per_origin=4,
                   training_origins_per_stock=4, test_origins_per_stock=1,
                   synthetic_shares=[0, .5, 1], classifier_samples=60,
                   bootstrap_samples=50, variants={"baseline": {}, "adaptive_entropy": {
                       "gate_reg_mode": "adaptive_entropy"}})
    unknown = set(overrides or {}) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    cfg.update(deepcopy(overrides or {}))
    if cfg["protocol"] == "chronological":
        if not cfg["start"] < cfg["train_end"] < cfg["validation_end"] < cfg["test_end"]:
            raise ValueError("Require start < train_end < validation_end < test_end")
    elif cfg["protocol"] == "paper_comparable":
        if not cfg["start"] < cfg["train_end"] == cfg["validation_end"] < cfg["test_end"]:
            raise ValueError("Paper profile requires start < train_end == validation_end < test_end")
    else:
        raise ValueError("Unknown protocol")
    if cfg["cohort_scope"] not in ("sample", "all") or cfg["generator_scope"] not in ("sample", "all_training"):
        raise ValueError("Invalid cohort/generator scope")
    for key in ["classifier_validation_stock_fraction", "generator_train_fraction"]:
        if not 0 < cfg[key] < 1:
            raise ValueError(f"{key} must be strictly between zero and one")
    if cfg["statistics_period"] not in ("train", "test"):
        raise ValueError("statistics_period must be train or test")
    for key in ["classifier_num_stocks", "financial_origins_per_stock"]:
        if cfg[key] is not None and (int(cfg[key]) != cfg[key] or cfg[key] < 1):
            raise ValueError(f"{key} must be a positive integer or null")
    for key in ["generator_seeds", "classifier_seeds", "horizons"]:
        if not cfg[key] or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f"{key} must be nonempty and unique")
    for key in ["num_stocks", "generator_epochs", "classifier_epochs", "paths_per_origin",
                "training_origins_per_stock", "test_origins_per_stock", "classifier_samples",
                "batch_size", "threads", "bootstrap_samples"]:
        if int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["classifier_samples"] % 3:
        raise ValueError("classifier_samples must be divisible by three (fixed balanced budget)")
    if any(h < 26 or int(h) != h for h in cfg["horizons"]):
        raise ValueError("Horizons must be integers >= 26 for the existing 21+5 classifier")
    if not cfg["variants"] or "baseline" not in cfg["variants"]:
        raise ValueError("variants must include baseline")
    for name, options in cfg["variants"].items():
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError(f"Unsafe variant name: {name!r}")
        control = options.get("comparison_baseline", "baseline")
        if control not in cfg["variants"] or (control == name and name != "baseline"):
            raise ValueError(f"Invalid comparison_baseline for {name}: {control!r}")
    if not cfg["synthetic_shares"] or len(set(cfg["synthetic_shares"])) != len(cfg["synthetic_shares"]) or any(
            not 0 <= s <= 1 for s in cfg["synthetic_shares"]):
        raise ValueError("synthetic_shares must be unique fractions in [0, 1]")
    return cfg
