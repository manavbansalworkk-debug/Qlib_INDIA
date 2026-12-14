"""Labels a close-t signal is allowed to predict."""

from __future__ import annotations

import pandas as pd


def forward_open_return(panel: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """Buy the next session's open, sell the open `horizon` sessions after that.

    Row order is trading sessions present in `panel`, per venue and symbol.
    A missing holiday is already absent. A halted name with no row is absent too.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1 session")
    bars = panel.sort_values(["venue", "symbol", "date"])
    grouped = bars.groupby(["venue", "symbol"], sort=False)["open"]
    entry = grouped.shift(-1)
    exit_ = grouped.shift(-(1 + horizon))
    label = exit_ / entry - 1
    label.name = f"fwd_open_{horizon}"
    return label.reindex(panel.index)
