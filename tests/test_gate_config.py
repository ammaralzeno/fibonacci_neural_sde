import pytest

from amgm.models.neural_SDE.gate_config import GATE_PRESETS, GateConfig
from amgm.models.neural_SDE.multi_runner import MultiAssetNeuralSDERunner
from amgm.models.neural_SDE.runner import NeuralSDERunner
from experiments.neural_SDE.trainer_cfg.neural_SDE import US_Stocks, US_Stocks_Multi


def test_overrides_hold_only_what_differs_from_the_original_model():
    assert GateConfig().overrides() == {}
    assert GateConfig(gate_inputs="features", entropy_beta=.3).overrides() == {
        "entropy_beta": .3, "model_cfg.gate_inputs": "features"}


@pytest.mark.parametrize("setting", ["gate_reg_mode", "gate_inputs", "gate_feature_set"])
def test_unknown_names_are_rejected(setting):
    with pytest.raises(ValueError, match=setting):
        GateConfig(**{setting: "missing"})


@pytest.mark.parametrize("name", GATE_PRESETS)
@pytest.mark.parametrize("trainer,runner", [(US_Stocks, NeuralSDERunner), (US_Stocks_Multi, MultiAssetNeuralSDERunner)])
def test_every_preset_configures_both_models(name, trainer, runner):
    gate, original = GATE_PRESETS[name], trainer.get_trainer_cfg()
    built = runner(**dict(gate.apply(original), compile_model=False))
    assert original == trainer.get_trainer_cfg()  # the input is not modified
    assert built.gate_reg_mode == gate.gate_reg_mode and built.entropy_beta == gate.entropy_beta
    assert (built.temperature_scheduler is not None) == (gate.gate_temperature_decay_steps > 0)
    assert built.model.gate_inputs == gate.gate_inputs and built.model.gate_feature_set == gate.gate_feature_set


def test_joint_variants_use_the_same_settings_as_the_presets():
    cfg = US_Stocks_Multi.apply_gate_variant(US_Stocks_Multi.get_trainer_cfg(), "regional_variance_features")
    expected = GATE_PRESETS["regional_variance_gate_features"]
    assert {key: cfg[key] for key in expected.overrides() if "." not in key} == {
        key: value for key, value in expected.overrides().items() if "." not in key}
    assert cfg["model_cfg"]["gate_inputs"] == expected.gate_inputs
