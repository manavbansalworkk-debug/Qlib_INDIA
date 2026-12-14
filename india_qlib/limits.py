"""Upper and lower circuit pins. A pin is a print, not a fill you can choose."""

from __future__ import annotations

import pandas as pd

# Cash circuit bands used on NSE and BSE. Prints land near the band, not on it.
BANDS = (0.02, 0.05, 0.10, 0.15, 0.20)


def _near_band(ret: pd.Series) -> pd.Series:
    move = ret.abs()
    distance = pd.concat([(move - band).abs() for band in BANDS], axis=1).min(axis=1)
    # 2% locks print around 1.7–2.3. Wider bands print within about half a point.
    tol = pd.Series(0.0035, index=ret.index)
    tol = tol.where(move < 0.035, 0.006)
    return distance.le(tol) & move.ge(0.015)


def circuit_flags(panel: pd.DataFrame) -> pd.DataFrame:
    ret = panel["close"] / panel["prev_close"] - 1
    tick = (panel["close"] * 0.002).clip(lower=0.01)
    pinned_up = (panel["high"] - panel["close"]).le(tick) & ret.gt(0)
    pinned_down = (panel["close"] - panel["low"]).le(tick) & ret.lt(0)
    on_band = _near_band(ret)
    flags = panel[["date", "venue", "symbol"]].copy()
    flags["day_ret"] = ret
    flags["buy_blocked"] = pinned_up & on_band
    flags["sell_blocked"] = pinned_down & on_band
    return flags


def open_buy_blocked(panel: pd.DataFrame) -> pd.Series:
    """True when the open itself is the upper circuit, so a buy at the open is not a chosen fill."""
    gap = panel["open"] / panel["prev_close"] - 1
    tick = (panel["open"] * 0.002).clip(lower=0.01)
    opened_at_high = (panel["high"] - panel["open"]).le(tick)
    blocked = _near_band(gap) & gap.gt(0) & opened_at_high
    blocked.name = "open_buy_blocked"
    return blocked


def entry_buy_blocked(panel: pd.DataFrame) -> pd.Series:
    """The next session's open-pin, aligned to the signal row. The last row of each name is missing."""
    bars = panel.sort_values(["venue", "symbol", "date"])
    flag = open_buy_blocked(bars)
    entry = flag.groupby([bars["venue"], bars["symbol"]], sort=False).shift(-1)
    entry.name = "entry_buy_blocked"
    return entry.reindex(panel.index)


def open_sell_blocked(panel: pd.DataFrame) -> pd.Series:
    """True when the open itself is the lower circuit, so a sale at the open is not a chosen fill."""
    gap = panel["open"] / panel["prev_close"] - 1
    tick = (panel["open"] * 0.002).clip(lower=0.01)
    opened_at_low = (panel["open"] - panel["low"]).le(tick)
    blocked = _near_band(gap) & gap.lt(0) & opened_at_low
    blocked.name = "open_sell_blocked"
    return blocked


def entry_sell_blocked(panel: pd.DataFrame) -> pd.Series:
    """The next session's lower open-pin, aligned to the signal row."""
    bars = panel.sort_values(["venue", "symbol", "date"])
    flag = open_sell_blocked(bars)
    entry = flag.groupby([bars["venue"], bars["symbol"]], sort=False).shift(-1)
    entry.name = "entry_sell_blocked"
    return entry.reindex(panel.index)
