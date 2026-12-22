"""The interface every generator implements: real prices in, price paths out."""
from __future__ import annotations

from typing import NamedTuple, Protocol

import numpy as np


class Rollout(NamedTuple):
    prices: np.ndarray                 # (n_paths, horizon + 1, N); the first step is the last real price
    gates: np.ndarray | None = None    # (n_paths, horizon, N, 3) for Neural SDEs, in the order of EXPERTS


class PathGenerator(Protocol):
    conditional: bool   # does it use the history, beyond the last price?
    joint: bool         # does it model dependence between the assets?

    def fit(self, train: np.ndarray, validation: np.ndarray, *, seed: int) -> None:
        """Fit on (T, N) training prices. validation holds the prices of the days that follow, for model selection."""

    def sample(self, history: np.ndarray, horizon: int, n_paths: int, *, seed: int) -> Rollout:
        """Continue the (lookback, N) real prices in history. Path m is one scenario for all assets."""
