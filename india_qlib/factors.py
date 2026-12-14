"""Alpha158-style features. Each value uses bars through that session's close only."""

from __future__ import annotations

import pandas as pd

WINDOWS = (5, 10, 20)
_KEYS = ["venue", "symbol"]


def alpha_features(panel: pd.DataFrame) -> pd.DataFrame:
    bars = panel.sort_values(_KEYS + ["date"]).reset_index(drop=True)
    grouped = bars.groupby(_KEYS, sort=False)
    close = bars["close"]
    open_ = bars["open"]
    high = bars["high"]
    low = bars["low"]
    span = (high - low).clip(lower=0) + 1e-12
    up = high - pd.concat([open_, close], axis=1).max(axis=1)
    down = pd.concat([open_, close], axis=1).min(axis=1) - low

    feat = bars[_KEYS + ["date"]].copy()
    feat["KMID"] = (close - open_) / open_
    feat["KLEN"] = (high - low) / open_
    feat["KMID2"] = (close - open_) / span
    feat["KUP"] = up / open_
    feat["KUP2"] = up / span
    feat["KLOW"] = down / open_
    feat["KLOW2"] = down / span
    feat["KSFT"] = (2 * close - high - low) / open_
    feat["KSFT2"] = (2 * close - high - low) / span

    for window in WINDOWS:
        past = grouped["close"].shift(window)
        feat[f"ROC{window}"] = past / close
        feat[f"MA{window}"] = grouped["close"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).mean()
        ) / close
        feat[f"STD{window}"] = grouped["close"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).std(ddof=0)
        ) / close
        feat[f"MAX{window}"] = grouped["high"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).max()
        ) / close
        feat[f"MIN{window}"] = grouped["low"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).min()
        ) / close
        roll_high = grouped["high"].transform(lambda s, w=window: s.rolling(w, min_periods=w).max())
        roll_low = grouped["low"].transform(lambda s, w=window: s.rolling(w, min_periods=w).min())
        feat[f"RSV{window}"] = (close - roll_low) / (roll_high - roll_low + 1e-12)
        feat[f"VMA{window}"] = grouped["volume"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).mean()
        ) / (bars["volume"] + 1e-12)
    return feat
