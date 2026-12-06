import torch
from torch import nn
from torchmetrics import MeanAbsoluteError

from amgm import config as amgm_config
from amgm.models.mlp_multi import NeuralSDEMoEMultiAsset

REGIONAL_VARIANCE = {
    "gate_reg_mode": "regional_variance", "entropy_beta": 7.0, "entropy_beta_min": 1.5,
    "expert_balance_lambda": 2.0, "gate_temperature_max": 5.0, "gate_temperature_min": 0.5,
    "gate_temperature_decay_steps": 800,
}
# MoE gate variants (top-level trainer_cfg overrides, plus model_cfg overrides under "model_cfg")
GATE_VARIANTS = {
    "baseline": {},
    "regional_variance": REGIONAL_VARIANCE,
    "regional_variance_features": {**REGIONAL_VARIANCE, "model_cfg": {"gate_inputs": "features"}},
}


def apply_gate_variant(trainer_cfg, name):
    overrides = dict(GATE_VARIANTS[name])
    trainer_cfg["model_cfg"] = dict(trainer_cfg["model_cfg"], **overrides.pop("model_cfg", {}))
    trainer_cfg.update(overrides)
    return trainer_cfg


def get_trainer_cfg():
    # Relationship-driven basket: same-sector assets (SectorCode 40), mean pairwise
    # return corr 0.84 in 2014-2017.
    basket = ["00674201", "14335601", "13376801", "01272601", "00764701"]
    n_assets = len(basket)

    run_cfg = dict(
        run_idx=1,
        run_name="US_Stocks_Multi",
        rng_seed=42,
        batch_size=64,
        num_workers=0,
        max_epochs=20,
    )

    dset_cfg = dict(
        issue_ids=basket,   # explicit basket of IssueIds; if empty, the n_assets assets with the most complete coverage are selected
        n_assets=n_assets,
        start_date="2014-12-31",
        end_date="2020-12-31",
        lookback_window=252,
        max_windows=None,   # optional cap on the number of windows (evenly spaced subsampling)
        dt= 1.0,        # dt in: X_{t+1} = X_t + mu(X_t) * dt + sigma(X_t) * sqrt(dt) * (L_R dW)_t
        price_value_col="ClAdjLoc",
        training_data_type="US_Stocks_Multi",
        data_source="local",  # "local" or "yahoo",
        dset_path=amgm_config.dataset_root / "data-20250505",
    )

    model_cfg = dict(
        _target_=NeuralSDEMoEMultiAsset,
        lookback_window=dset_cfg["lookback_window"],
        n_assets=n_assets,  # overwritten at runtime with the actual basket size
        num_features=7,
        hidden_sizes=[32, 16],
        corr_init=None,     # overwritten at runtime with the increment correlation of the training data
        use_context=True,   # Experiment 3 ablation flag: portfolio context in gate/expert inputs
        learn_corr=True,    # Experiment 3 ablation flag: learn R (False freezes R = I)
        gate_inputs="h",    # "h" (legacy), "features" (gate sees only per-asset gate features) or "h+features"
        gate_feature_set="price_v1",
    )

    trainer_cfg = dict(
        run_cfg=run_cfg,
        dset_cfg=dset_cfg,
        model_cfg=model_cfg,
        loss_cfg=dict(_target_=nn.MSELoss),
        acc_cfg=dict(_target_=MeanAbsoluteError),
        optim_cfg=dict(_target_=torch.optim.Adam, lr=1e-3, weight_decay=1e-5),
        sched_cfg=None,
        entropy_beta=0.1,   # Regularization strength for entropy loss in MoE model. Set to 0.0 to disable entropy regularization.
        entropy_beta_min=1e-2,
        entropy_beta_warmup_steps=200,
        entropy_beta_decay_steps=800,     # Set to 0 to have a constant entropy_beta value during training
        gate_reg_mode="entropy",
        gate_temperature_max=1.0,
        gate_temperature_min=1.0,
        gate_temperature_decay_steps=0,
        expert_balance_lambda=0,
        checkpoint_monitor="val/loss_sde",
        compile_model=False,  # CPU training: torch.compile needs Python dev headers and gains little for this model size
    )

    return trainer_cfg
