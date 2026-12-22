"""Load trained Neural SDE runners. This is the only place that turns a checkpoint file into a model."""
import pickle
import types
from pathlib import Path

import torch

from amgm.models.neural_SDE.multi_runner import MultiAssetNeuralSDERunner
from amgm.models.neural_SDE.runner import NeuralSDERunner


class _PortableUnpickler(pickle.Unpickler):
    """Read paths saved on another operating system or, as pathlib._local, by Python 3.13."""

    def find_class(self, module, name):
        if module in ("pathlib", "pathlib._local") and name in ("Path", "PosixPath", "WindowsPath"):
            return Path
        return super().find_class(module, name)


def read_checkpoint(path):
    """Read a checkpoint file into a dictionary on the CPU."""
    portable_pickle = types.ModuleType("portable_pickle")
    portable_pickle.Unpickler = _PortableUnpickler
    portable_pickle.load = pickle.load
    return torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False, pickle_module=portable_pickle)


def _current_names(state_dict):
    """Undo the prefixes of compiled models and the old name of the encoder."""
    renamed = {}
    for key, value in state_dict.items():
        key = key.replace("model._orig_mod.", "model.", 1)
        renamed[key.replace("model.backbone.", "model.encoder.", 1)] = value
    return renamed


def load_runner(path, restore_temperature=True):
    """Return ``(runner, checkpoint)`` in evaluation mode, for the single-asset and the joint model.

    ``restore_temperature=False`` samples the gate at temperature 1 whatever the training used. It only exists
    to reproduce results from before the shared loader.
    """
    checkpoint = read_checkpoint(path)
    params = checkpoint.get("hyper_parameters")
    if not isinstance(params, dict):
        raise RuntimeError(f"Cannot load checkpoint without hyper_parameters: {path}")
    params = dict(params, compile_model=False)
    joint = "n_assets" in params["model_cfg"]
    runner = (MultiAssetNeuralSDERunner if joint else NeuralSDERunner)(**params)
    runner.load_state_dict(_current_names(checkpoint["state_dict"]), strict=True)
    if restore_temperature:
        runner.on_load_checkpoint(checkpoint)
    return runner.eval(), checkpoint
