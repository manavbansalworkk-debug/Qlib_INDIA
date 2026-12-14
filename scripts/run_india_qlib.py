"""Download NSE/BSE cash bhavcopies and score close-known factors.

Raw files stay in data/india_qlib/raw. Results land next to them.
Prices are unadjusted exchange prints. A move past 30% that is not a
circuit pin is treated as a corporate action or a bad print and is kept
out of the IC sample.
"""

from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from india_qlib.bhav import from_bhav, liquid_mask
from india_qlib.costs import delivery_round_trip
from india_qlib.factors import alpha_features
from india_qlib.ic import daily_spearman
from india_qlib.labels import forward_open_return
from india_qlib.limits import circuit_flags

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "india_qlib" / "raw"
OUT = ROOT / "data" / "india_qlib"
# Five years back from the last complete cash session, 11 Dec 2026.
START = date(2021, 12, 14)
END = date(2026, 12, 11)
HORIZON = 5
MIN_PRICE = 10.0
MIN_VALUE = 1_000_000.0  # rupees on the signal day
FEATURES = ["KMID", "ROC5", "ROC10", "ROC20", "STD20", "RSV20", "VMA20"]
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

SOURCES = {
    "nse": "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip",
    "bse": "https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.csv",
}
# UDiFF files begin in 2024. Earlier NSE sessions use the older cash bhavcopy.
OLD_NSE = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{year}/{mon}/cm{dd}{mon}{year}bhav.csv.zip"
)


def weekdays(start: date, end: date) -> list[date]:
    days = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": UA})
    with urlopen(request, timeout=40) as response:
        return response.read()


def _csv_bytes(payload: bytes) -> bytes | None:
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            name = archive.namelist()[0]
            payload = archive.read(name)
    head = payload.lstrip()
    if head.startswith(b"TradDt") or head.startswith(b"SYMBOL"):
        return head
    return None


def _urls(venue: str, day: date) -> list[str]:
    ymd = f"{day:%Y%m%d}"
    urls = [SOURCES[venue].format(ymd=ymd)]
    if venue == "nse":
        mon = day.strftime("%b").upper()
        urls.append(OLD_NSE.format(year=f"{day:%Y}", mon=mon, dd=f"{day:%d}"))
    return urls


def download_one(venue: str, day: date) -> str:
    path = RAW / f"{venue}_{day:%Y%m%d}.csv"
    if path.exists():
        head = path.read_bytes()[:12].lstrip()
        if head.startswith(b"TradDt") or head.startswith(b"SYMBOL"):
            return "cached"
    for url in _urls(venue, day):
        try:
            payload = _csv_bytes(_fetch(url))
        except Exception:
            payload = None
        if payload is not None:
            path.write_bytes(payload)
            return "downloaded"
    return "missing"


def download_all() -> dict[str, int]:
    RAW.mkdir(parents=True, exist_ok=True)
    counts = {"cached": 0, "downloaded": 0, "missing": 0}
    jobs = [(venue, day) for day in weekdays(START, END) for venue in ("nse", "bse")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(download_one, venue, day) for venue, day in jobs]
        done = 0
        for future in as_completed(futures):
            counts[future.result()] += 1
            done += 1
            if done % 250 == 0:
                print(f"downloads {done}/{len(futures)} {counts}", flush=True)
    print(f"downloads done {counts}", flush=True)
    return counts


def load_panel() -> tuple[pd.DataFrame, dict]:
    frames = []
    bad_files = []
    for path in sorted(RAW.glob("*.csv")):
        venue = path.name.split("_", 1)[0].upper()
        if venue not in {"NSE", "BSE"}:
            continue
        try:
            frames.append(from_bhav(pd.read_csv(path), venue))
        except Exception as exc:
            bad_files.append(f"{path.name}: {exc}")
    panel = pd.concat(frames, ignore_index=True)
    before = len(panel)
    panel = panel.drop_duplicates(["venue", "symbol", "date"], keep="last")
    duplicates = before - len(panel)
    ohlc_bad = (
        panel["high"].lt(panel[["open", "close"]].max(axis=1) - 0.05)
        | panel["low"].gt(panel[["open", "close"]].min(axis=1) + 0.05)
        | panel["high"].lt(panel["low"])
    )
    quality = {
        "rows_loaded": int(before),
        "duplicate_rows_dropped": int(duplicates),
        "ohlc_rows_dropped": int(ohlc_bad.sum()),
        "bad_files": bad_files,
        "sessions": int(panel["date"].nunique()),
        "first_date": str(panel["date"].min().date()),
        "last_date": str(panel["date"].max().date()),
    }
    panel = panel.loc[~ohlc_bad].reset_index(drop=True)
    isin_splits = 0
    if "isin" in panel.columns:
        counts = panel.groupby(["venue", "symbol"])["isin"].nunique()
        isin_splits = int((counts > 1).sum())
    quality["symbols_with_two_isins"] = isin_splits
    return panel, quality


def research_frame(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    features = alpha_features(panel)
    flags = circuit_flags(panel)
    frame = panel.merge(features, on=["venue", "symbol", "date"], how="left")
    frame = frame.merge(
        flags[["date", "venue", "symbol", "buy_blocked", "sell_blocked"]],
        on=["date", "venue", "symbol"],
        how="left",
    )
    frame["label"] = forward_open_return(frame, horizon=HORIZON)
    day_ret = frame["close"] / frame["prev_close"] - 1
    corporate = day_ret.abs().gt(0.30) & ~frame["buy_blocked"].fillna(False) & ~frame["sell_blocked"].fillna(False)
    frame["corporate_or_bad"] = corporate
    # A label that crosses one of those prints is not a return.
    ordered = frame.sort_values(["venue", "symbol", "date"])
    bad_by_row = ordered["corporate_or_bad"].to_numpy()
    venues = ordered["venue"].to_numpy()
    symbols = ordered["symbol"].to_numpy()
    mark = [False] * len(ordered)
    for start, end in _symbol_slices(venues, symbols):
        bad = bad_by_row[start:end]
        for i in range(end - start):
            if bad[i + 1 : i + 2 + HORIZON].any():
                mark[start + i] = True
    frame["label_crosses_bad_print"] = pd.Series(mark, index=ordered.index).reindex(frame.index).fillna(False)
    keep = (
        liquid_mask(frame)
        & frame["close"].ge(MIN_PRICE)
        & frame["value"].ge(MIN_VALUE)
        & ~frame["corporate_or_bad"]
        & ~frame["label_crosses_bad_print"]
    )
    sample = frame.loc[keep].copy()
    meta = {
        "corporate_or_bad_prints": int(corporate.sum()),
        "rows_in_ic_sample": int(len(sample)),
        "price_floor_inr": MIN_PRICE,
        "value_floor_inr": MIN_VALUE,
        "horizon_sessions": HORIZON,
        "entry": "next session open",
        "exit": f"open {HORIZON} sessions after entry",
        "adjustment": "none; exchange print",
    }
    return sample, meta


def _symbol_slices(venues, symbols):
    start = 0
    for i in range(1, len(symbols)):
        if venues[i] != venues[i - 1] or symbols[i] != symbols[i - 1]:
            yield start, i
            start = i
    yield start, len(symbols)


def score(sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = []
    daily_parts = []
    for venue, group in sample.groupby("venue"):
        for feature in FEATURES:
            daily = daily_spearman(group, feature, "label", min_names=50)
            if daily.empty:
                continue
            daily = daily.copy()
            daily["venue"] = venue
            daily["feature"] = feature
            daily_parts.append(daily[["date", "venue", "feature", "ic", "names"]])
            summaries.append(
                {
                    "venue": venue,
                    "feature": feature,
                    "ic": round(float(daily["ic"].mean()), 4),
                    "icir": round(float(daily["ic"].mean() / daily["ic"].std(ddof=0)), 3) if daily["ic"].std(ddof=0) else None,
                    "days": int(len(daily)),
                    "median_names": int(daily["names"].median()),
                    "hit_rate": round(float((daily["ic"] > 0).mean()), 3),
                }
            )
    summary = pd.DataFrame(summaries).sort_values(["venue", "ic"], ascending=[True, False])
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    return summary, daily


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    downloads = download_all()
    panel, quality = load_panel()
    sample, sample_meta = research_frame(panel)
    summary, daily = score(sample)
    summary.to_csv(OUT / "ic_summary.csv", index=False)
    daily.to_csv(OUT / "ic_daily.csv", index=False)
    blocked = {
        "buy_blocked_rows": int(sample["buy_blocked"].sum()),
        "sell_blocked_rows": int(sample["sell_blocked"].sum()),
        "ic_rows": int(len(sample)),
    }
    cost = delivery_round_trip(100_000, slippage_bps=10)
    meta = {
        "ran_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sources": SOURCES,
        "window": {"start": START.isoformat(), "end": END.isoformat()},
        "downloads": downloads,
        "quality": quality,
        "sample": sample_meta,
        "circuits_in_sample": blocked,
        "delivery_round_trip_per_lakh": {key: round(value, 2) for key, value in cost.items()},
        "note": "STT, stamp and exchange figures are a cash-delivery estimate, not a live statutory card.",
    }
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(summary.to_string(index=False))
    print(json.dumps({"downloads": downloads, "quality": quality, "circuits": blocked}, indent=2))


if __name__ == "__main__":
    main()
