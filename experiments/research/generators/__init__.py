"""All generators by name. To add one, implement PathGenerator and register a function (cfg, folder) -> generator."""
from functools import partial

from experiments.research.generators.base import PathGenerator, Rollout  # noqa: F401
from experiments.research.generators.baselines import CorrelatedGBM, Vasicek
from experiments.research.generators.nsde import NeuralSDE

GENERATORS = {
    "nsde_full": NeuralSDE,
    "nsde_corr_only": partial(NeuralSDE, use_context=False),
    "nsde_context_only": partial(NeuralSDE, learn_corr=False),
    "nsde_independent": partial(NeuralSDE, use_context=False, learn_corr=False),
    "nsde_single": partial(NeuralSDE, joint=False),
    "gbm_train": lambda cfg, folder: CorrelatedGBM("train"),
    "gbm_history": lambda cfg, folder: CorrelatedGBM("history"),
    "vasicek": lambda cfg, folder: Vasicek(),
}


def build(name, cfg, folder):
    """Create a generator; folder is where it may keep trained models."""
    if name not in GENERATORS:
        raise ValueError(f"Unknown generator {name!r}; choose from {sorted(GENERATORS)}")
    return GENERATORS[name](cfg, folder)
