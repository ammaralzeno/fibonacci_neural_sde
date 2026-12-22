"""Prices, chronological split and forecast origins, identical for every generator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amgm import config as amgm_config
from amgm.data.loading import load_sebx_am_data


@dataclass(frozen=True)
class PricePanel:
    """Adjusted closing prices on the trading days shared by all assets."""

    dates: np.ndarray    # (T,) "YYYY-MM-DD", increasing
    prices: np.ndarray   # (T, N)
    assets: tuple[str, ...]

    def between(self, after, until):
        """Prices of the days with after < date <= until."""
        return self.prices[(self.dates > after) & (self.dates <= until)]


@dataclass(frozen=True)
class Origin:
    date: str             # last day a generator may see
    history: np.ndarray   # (lookback, N), ends on date
    future: np.ndarray    # (horizon + 1, N), starts with the price on date
    future_end: str


def make_panel(frame, assets, start, end):
    """Build a panel from a long table with the columns IssueId, Date and ClAdjLoc."""
    frame = frame[frame.IssueId.isin(assets) & frame.Date.between(start, end)]
    missing = sorted(set(assets) - set(frame.IssueId))
    if missing:
        raise ValueError(f"No prices between {start} and {end} for {missing}")
    wide = frame.pivot(index="Date", columns="IssueId", values="ClAdjLoc")[list(assets)].sort_index()
    wide = wide.where(wide > 0).dropna()  # the raw data has a few prices of zero
    return PricePanel(wide.index.strftime("%Y-%m-%d").to_numpy(dtype=str), wide.to_numpy(np.float64), tuple(assets))


def load_panel(cfg, data_dir=amgm_config.am_dataset_dir):
    return make_panel(load_sebx_am_data(data_dir)["security_data"], cfg.universe, cfg.periods.start,
                      cfg.periods.test_end)


def split(panel, periods):
    """Prices for fitting and for model selection. Neither contains a day of the test period."""
    train = panel.prices[panel.dates <= periods.train_end]
    return train, panel.between(periods.train_end, periods.validation_end)


def test_origins(panel, cfg):
    """Origins whose futures lie in the test period and do not overlap, evenly thinned to max_origins."""
    first = int(np.searchsorted(panel.dates, cfg.periods.validation_end, side="right")) - 1
    first = max(first, cfg.lookback - 1)
    positions = list(range(first, len(panel.dates) - cfg.horizon, cfg.horizon))
    if not positions:
        raise ValueError(f"The test period is too short for a horizon of {cfg.horizon} days")
    if cfg.max_origins and len(positions) > cfg.max_origins:
        positions = [positions[i] for i in np.linspace(0, len(positions) - 1, cfg.max_origins, dtype=int)]
    return [Origin(str(panel.dates[i]), panel.prices[i - cfg.lookback + 1:i + 1], panel.prices[i:i + cfg.horizon + 1],
                   str(panel.dates[i + cfg.horizon])) for i in positions]


test_origins.__test__ = False  # not a pytest test


def other_windows(panel, origin):
    """Real windows as long as the future of origin that do not overlap it, shape (windows, horizon + 1, N)."""
    steps = len(origin.future) - 1
    position = int(np.searchsorted(panel.dates, origin.date))
    starts = [s for s in range(position % steps, len(panel.dates) - steps, steps) if s != position]
    return panel.prices[np.add.outer(np.array(starts, dtype=int), np.arange(steps + 1))]
