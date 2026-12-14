"""Official UDiFF cash bhavcopy rows to one daily panel."""

from __future__ import annotations

import pandas as pd

# NSE EQ and BSE A/B can be bought and sold across sessions at most brokers.
# BE, BZ, SM, ST and the BSE trade-for-trade groups cannot be squared the same day.
LIQUID_SERIES = {("NSE", "EQ"), ("BSE", "A"), ("BSE", "B")}

_BHAV = {
    "TradDt": "date",
    "TckrSymb": "symbol",
    "SctySrs": "series",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "PrvsClsgPric": "prev_close",
    "TtlTradgVol": "volume",
    "TtlTrfVal": "value",
    "ISIN": "isin",
    "FinInstrmTp": "instrument_type",
    # NSE cash files before the UDiFF layout.
    "TIMESTAMP": "date",
    "SYMBOL": "symbol",
    "SERIES": "series",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "PREVCLOSE": "prev_close",
    "TOTTRDQTY": "volume",
    "TOTTRDVAL": "value",
}

_REQUIRED = ("date", "symbol", "open", "high", "low", "close", "prev_close", "volume", "value")


def from_bhav(frame: pd.DataFrame, venue: str) -> pd.DataFrame:
    """Keep cash stocks. `value` is rupees, as on the exchange file."""
    venue = venue.upper()
    if venue not in {"NSE", "BSE"}:
        raise ValueError("venue must be NSE or BSE")
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    renamed = frame.rename(columns={k: v for k, v in _BHAV.items() if k in frame.columns})
    missing = [col for col in _REQUIRED if col not in renamed.columns]
    if missing:
        raise ValueError(f"bhavcopy missing {missing}")
    out = renamed.copy()
    if "instrument_type" in out.columns:
        out = out[out["instrument_type"].astype(str).str.upper().eq("STK")]
    out["date"] = pd.to_datetime(out["date"])
    out["venue"] = venue
    out["symbol"] = out["symbol"].astype(str).str.strip()
    if "series" not in out.columns:
        out["series"] = ""
    out["series"] = out["series"].astype(str).str.strip().str.upper()
    for col in ("open", "high", "low", "close", "prev_close", "volume", "value"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[out["close"].gt(0) & out["prev_close"].gt(0)]
    keep = ["date", "venue", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume", "value"]
    if "isin" in out.columns:
        keep.append("isin")
    return out[keep].sort_values(["symbol", "date"]).reset_index(drop=True)


def liquid_mask(panel: pd.DataFrame) -> pd.Series:
    key = list(zip(panel["venue"], panel["series"]))
    return pd.Series([pair in LIQUID_SERIES for pair in key], index=panel.index)
