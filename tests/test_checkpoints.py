import pytest
import torch
from lightning import Trainer

from amgm.models.neural_SDE.checkpoints import load_runner
from amgm.models.neural_SDE.gate_config import GATE_PRESETS
from amgm.models.neural_SDE.multi_runner import MultiAssetNeuralSDERunner
from amgm.models.neural_SDE.runner import NeuralSDERunner
from experiments.neural_SDE.generate_samples import _load_model_checkpoint
from experiments.neural_SDE.generate_samples_multi import _load_multi_checkpoint
from experiments.neural_SDE.trainer_cfg.neural_SDE import US_Stocks, US_Stocks_Multi


@pytest.fixture(params=["single", "joint"])
def saved(request, tmp_path):
    """A runner at gate temperature 0.5 and its checkpoint file."""
    joint = request.param == "joint"
    params = GATE_PRESETS["regional_variance_gate_features"].apply(
        (US_Stocks_Multi if joint else US_Stocks).get_trainer_cfg())
    runner = (MultiAssetNeuralSDERunner if joint else NeuralSDERunner)(**dict(params, compile_model=False))
    runner.temperature_scheduler.current_step = 5000
    runner.model.gate_temperature = .5
    trainer = Trainer(logger=False, enable_checkpointing=False, accelerator="cpu")
    trainer.strategy.connect(runner)
    trainer.save_checkpoint(tmp_path / "model.ckpt")
    return runner, tmp_path / "model.ckpt"


def test_round_trip_restores_class_weights_and_temperature(saved):
    runner, path = saved
    loaded, checkpoint = load_runner(path)
    assert type(loaded) is type(runner) and not loaded.training
    assert loaded.model.gate_temperature == .5
    for name, value in runner.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value), name
    assert "hyper_parameters" in checkpoint


def test_sampling_scripts_use_the_trained_temperature(saved):
    runner, path = saved
    load = _load_multi_checkpoint if isinstance(runner, MultiAssetNeuralSDERunner) else _load_model_checkpoint
    assert load(path).model.gate_temperature == .5


def test_names_of_compiled_and_early_models_are_translated(saved):
    runner, path = saved
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["state_dict"] = {key.replace("model.", "model._orig_mod.", 1).replace("encoder.", "backbone."): value
                                for key, value in checkpoint["state_dict"].items()}
    torch.save(checkpoint, path)
    assert torch.equal(load_runner(path)[0].model.encoder[0].weight, runner.model.encoder[0].weight)


def test_file_without_configuration_is_rejected(tmp_path):
    torch.save({"state_dict": {}}, tmp_path / "bare.ckpt")
    with pytest.raises(RuntimeError, match="hyper_parameters"):
        load_runner(tmp_path / "bare.ckpt")
