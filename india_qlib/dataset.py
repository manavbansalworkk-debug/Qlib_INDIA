"""One research table: features known at the close, the later open-to-open label, and next-open pins."""

from __future__ import annotations

import pandas as pd

from india_qlib.bhav import liquid_mask
from india_qlib.factors import alpha_features
from india_qlib.labels import forward_open_return
from india_qlib.limits import circuit_flags, entry_buy_blocked, entry_sell_blocked

FEATURE_COLUMNS = [
    "KMID",
    "KLEN",
    "KMID2",
    "KUP",
    "KUP2",
    "KLOW",
    "KLOW2",
    "KSFT",
    "KSFT2",
    "ROC5",
    "MA5",
    "STD5",
    "MAX5",
    "MIN5",
    "RSV5",
    "VMA5",
    "ROC10",
    "MA10",
    "STD10",
    "MAX10",
    "MIN10",
    "RSV10",
    "VMA10",
    "ROC20",
    "MA20",
    "STD20",
    "MAX20",
    "MIN20",
    "RSV20",
    "VMA20",
]


def build_dataset(
    panel: pd.DataFrame,
    horizon: int = 5,
    min_price: float = 10.0,
    min_value: float = 1_000_000.0,
) -> pd.DataFrame:
    """Liquid cash names only. A feature on date t uses that close and earlier sessions."""
    panel = panel.drop_duplicates(["venue", "symbol", "date"], keep="last").reset_index(drop=True)
    features = alpha_features(panel)
    flags = circuit_flags(panel)
    frame = panel.merge(features, on=["venue", "symbol", "date"], how="left")
    frame = frame.merge(
        flags[["date", "venue", "symbol", "buy_blocked", "sell_blocked"]],
        on=["date", "venue", "symbol"],
        how="left",
    )
    frame["label"] = forward_open_return(frame, horizon=horizon)
    pins = panel[["venue", "symbol", "date"]].copy()
    pins["entry_buy_blocked"] = entry_buy_blocked(panel).to_numpy()
    pins["entry_sell_blocked"] = entry_sell_blocked(panel).to_numpy()
    frame = frame.merge(pins, on=["venue", "symbol", "date"], how="left")
    keep = liquid_mask(frame) & frame["close"].ge(min_price) & frame["value"].ge(min_value)
    sample = frame.loc[keep].drop_duplicates(["venue", "symbol", "date"], keep="last")
    return sample.sort_values(["date", "venue", "symbol"]).reset_index(drop=True)
