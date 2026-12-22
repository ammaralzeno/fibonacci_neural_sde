"""The interface for the trading strategies F1-F3. The strategies and the backtest are not written yet."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TradingRules:
    """Assumptions shared by every strategy and every data source.

    The values are placeholders until the team has decided on task F4. Pass this object to the backtest instead of
    writing numbers there, so that the decision is a change in one place.
    """

    cost_bps: float = 5.0        # basis points of the traded value, per side
    max_gross: float = 1.0       # largest sum of absolute weights
    risk_free: float = 0.0       # per year

    def __post_init__(self):
        if self.cost_bps < 0 or self.max_gross <= 0:
            raise ValueError("Require cost_bps >= 0 and max_gross > 0")


class Strategy(Protocol):
    name: str

    def weights(self, prices: np.ndarray) -> np.ndarray:
        """Portfolio weights decided at the last close in prices and held until the next close.

        prices has shape (..., t + 1, N) and contains nothing after the decision; the result has shape (..., N).
        Leading axes are scenarios, so that 1000 paths can be handled in one call. The real days before the origin
        are included for warm-up but are never traded.
        """
