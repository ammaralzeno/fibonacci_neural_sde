"""Settings of a paper experiment. Everything that can change a result is a field of ExperimentConfig."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from amgm.models.neural_SDE.gate_config import GATE_PRESETS
from experiments.neural_SDE.run_exp3_multi import PORTFOLIOS  # noqa: F401  (part of this module's interface)


@dataclass(frozen=True)
class Periods:
    """A day belongs to the part that contains it. Windows are assigned by the day they predict."""

    start: str
    train_end: str
    validation_end: str
    test_end: str

    def __post_init__(self):
        if not self.start < self.train_end < self.validation_end < self.test_end:
            raise ValueError("Require start < train_end < validation_end < test_end")


# "proposal" stands in until the team has fixed T1-T2
PERIODS = {"proposal": Periods("2014-12-31", "2016-12-31", "2017-12-31", "2020-12-31")}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str                          # folder name of the experiment
    universe: tuple[str, ...]          # IssueIds, modelled together
    generators: tuple[str, ...]        # names from experiments.research.generators.GENERATORS
    periods: Periods = PERIODS["proposal"]
    gate: str = "baseline"             # name from GATE_PRESETS, used by the Neural SDE generators
    seeds: tuple[int, ...] = (1, 2, 3)
    horizon: int = 252                 # days per path
    n_paths: int = 1000                # paths per origin and seed
    max_origins: int | None = None     # None: every non-overlapping origin of the test period
    lookback: int = 252
    epochs: int = 20
    batch_size: int = 64
    hidden_sizes: tuple[int, ...] = (32, 16)

    def __post_init__(self):
        for field in ("universe", "generators", "seeds", "hidden_sizes"):
            value = getattr(self, field)
            if isinstance(value, str):
                raise ValueError(f"{field} must be a list, not a single string")
            object.__setattr__(self, field, tuple(value))
            if not value or len(set(value)) != len(value) and field != "hidden_sizes":
                raise ValueError(f"{field} must be nonempty and unique")
        if isinstance(self.periods, dict):
            object.__setattr__(self, "periods", Periods(**self.periods))
        if self.gate not in GATE_PRESETS:
            raise ValueError(f"Unknown gate={self.gate!r}; choose from {sorted(GATE_PRESETS)}")
        if not self.name or any(not (c.isalnum() or c in "_-") for c in self.name):
            raise ValueError(f"name is used as a folder, so use letters, digits, _ and -: {self.name!r}")
        for field in ("horizon", "n_paths", "lookback", "epochs", "batch_size"):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def key(self):
        """Short hash of every setting except the name; identifies the run folder."""
        settings = {k: v for k, v in self.to_dict().items() if k != "name"}
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]


def quick(cfg):
    """The same experiment in about a minute, to check that it runs. Its numbers mean nothing."""
    return replace(cfg, universe=cfg.universe[:2], seeds=cfg.seeds[:1], n_paths=50, max_origins=1)
