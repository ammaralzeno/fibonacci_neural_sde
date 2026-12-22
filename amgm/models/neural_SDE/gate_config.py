"""Gate settings shared by the single-asset and the joint model.

``GateConfig`` collects every setting that defines a gate variant. ``GATE_PRESETS`` is the only list of
variants; the names and formats used by the older scripts are derived from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

from amgm.models.neural_SDE.gate_features import GATE_INPUT_MODES, get_gate_feature_set
from amgm.models.neural_SDE.gate_regularizers import GATE_REGULARIZERS

MODEL_FIELDS = ("gate_inputs", "gate_feature_set", "gate_feature_options")


@dataclass(frozen=True)
class GateConfig:
    """Defaults are the original model: entropy reward, constant temperature 1, gate input h."""

    gate_reg_mode: str = "entropy"
    entropy_beta: float = 0.1
    entropy_beta_min: float = 0.01
    entropy_beta_warmup_steps: int = 200
    entropy_beta_decay_steps: int = 800
    adaptive_entropy_clip: float = 0.1
    gate_temperature_max: float = 1.0
    gate_temperature_min: float = 1.0
    gate_temperature_warmup_steps: int = 200
    gate_temperature_decay_steps: int = 0
    expert_balance_lambda: float = 0.0
    gate_inputs: str = "h"
    gate_feature_set: str = "price_v1"
    gate_feature_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.gate_reg_mode not in GATE_REGULARIZERS:
            raise ValueError(f"Unknown gate_reg_mode={self.gate_reg_mode!r}; choose from {sorted(GATE_REGULARIZERS)}")
        if self.gate_inputs not in GATE_INPUT_MODES:
            raise ValueError(f"Unknown gate_inputs={self.gate_inputs!r}; choose from {GATE_INPUT_MODES}")
        get_gate_feature_set(self.gate_feature_set)

    def model_options(self):
        """Settings that belong in ``model_cfg``."""
        return {name: getattr(self, name) for name in MODEL_FIELDS}

    def runner_options(self):
        """Settings that are arguments of the training runner."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name not in MODEL_FIELDS}

    def overrides(self, model_prefix="model_cfg."):
        """Only the settings that differ from the original model, with a prefix for the model settings."""
        default = GateConfig()
        return {(model_prefix if f.name in MODEL_FIELDS else "") + f.name: getattr(self, f.name)
                for f in fields(self) if getattr(self, f.name) != getattr(default, f.name)}

    def apply(self, trainer_cfg):
        """Return a copy of ``trainer_cfg`` with every gate setting taken from this object."""
        return dict(trainer_cfg, model_cfg=dict(trainer_cfg["model_cfg"], **self.model_options()),
                    **self.runner_options())


TEMPERATURE = dict(gate_temperature_max=5.0, gate_temperature_min=0.5, gate_temperature_decay_steps=800)
REGIONAL_VARIANCE = dict(gate_reg_mode="regional_variance", entropy_beta=7.0, entropy_beta_min=1.5,
                         expert_balance_lambda=2.0, **TEMPERATURE)

GATE_PRESETS = {
    "baseline": GateConfig(),
    "adaptive_entropy": GateConfig(gate_reg_mode="adaptive_entropy"),
    "temperature": GateConfig(**TEMPERATURE),
    "regional_variance": GateConfig(**REGIONAL_VARIANCE),
    "mutual_info": GateConfig(gate_reg_mode="mutual_info", expert_balance_lambda=0.1),
    "baseline_gate_features": GateConfig(gate_inputs="features"),
    "regional_variance_gate_features": GateConfig(**REGIONAL_VARIANCE, gate_inputs="features"),
    "regional_variance_vol_only": GateConfig(**REGIONAL_VARIANCE, gate_inputs="features", gate_feature_set="vol_only"),
    "regional_variance_h_plus_features": GateConfig(**REGIONAL_VARIANCE, gate_inputs="h+features"),
}
