"""Residual ROC5, the long-only book, and the Marchenko-Pastur coefficient.

The hypothesis was fixed before this run: NSE EQ, residual ROC5, long-only.
July through October is the design window. November and December are the check.
BSE is reported as a replication, not as a second search.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from india_qlib.book import held_every, long_only_path
from india_qlib.costs import delivery_round_trip
from india_qlib.ic import daily_spearman
from india_qlib.limits import entry_buy_blocked
from india_qlib.residual import cross_section_residuals
from india_qlib.rmt import (
    balanced_returns,
    correlation_from_returns,
    noise_excess,
    signal_alignment,
)

OUT = ROOT / "data" / "india_qlib"
DESIGN_END = pd.Timestamp("2026-10-31")
STEP = 5


def _loader():
    spec = importlib.util.spec_from_file_location("india_qlib_run", ROOT / "scripts" / "run_india_qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _window(dates: pd.Series) -> pd.Series:
    return pd.Series(np.where(pd.to_datetime(dates) <= DESIGN_END, "design", "holdout"), index=dates.index)


def _mean_ic(frame: pd.DataFrame, signal: str, label: str) -> dict | None:
    daily = daily_spearman(frame, signal, label, min_names=50)
    if daily.empty:
        return None
    std = float(daily["ic"].std(ddof=0))
    return {
        "ic": round(float(daily["ic"].mean()), 4),
        "icir": round(float(daily["ic"].mean() / std), 3) if std else None,
        "days": int(len(daily)),
        "hit_rate": round(float((daily["ic"] > 0).mean()), 3),
    }


def _book_summary(path: pd.DataFrame, round_trip_bps: float) -> list[dict]:
    held = held_every(path, STEP)
    held["window"] = _window(held["date"]).to_numpy()
    rows = []
    for (venue, window), group in held.groupby(["venue", "window"], sort=True):
        replaced = group["replaced"].dropna()
        turnover = float(replaced.mean()) if len(replaced) else 0.0
        gross_bps = float(group["excess"].mean()) * 1e4
        rows.append(
            {
                "venue": venue,
                "window": window,
                "holds": int(len(group)),
                "gross_excess_bps": round(gross_bps, 1),
                "names_replaced": round(turnover, 3),
                "cost_bps": round(turnover * round_trip_bps, 1),
                "net_excess_bps": round(gross_bps - turnover * round_trip_bps, 1),
            }
        )
    return rows


def _rmt(panel: pd.DataFrame, sample: pd.DataFrame) -> dict:
    nse = panel[panel["venue"].eq("NSE")].sort_values(["symbol", "date"]).copy()
    nse["ret1"] = nse.groupby("symbol", sort=False)["close"].pct_change()
    nse["log_value"] = np.log(nse["value"].where(nse["value"].gt(0)))
    resid = cross_section_residuals(nse, ["ret1"], "log_value", min_names=50)
    nse = nse.join(resid)
    design = nse[nse["date"].le(DESIGN_END)]
    liquidity = (
        sample[sample["venue"].eq("NSE") & sample["date"].le(DESIGN_END)]
        .groupby("symbol")["value"]
        .median()
        .sort_values(ascending=False)
    )
    ordered = [symbol for symbol in liquidity.index if symbol in set(design["symbol"])]
    wide = (
        design.pivot_table(index="date", columns="symbol", values="ret1_resid", aggfunc="last")
        .reindex(columns=ordered)
    )
    clean = balanced_returns(wide, max_names=60)
    if clean.shape[1] < 2:
        return {"status": "not enough complete names"}
    report = noise_excess(correlation_from_returns(clean), n_obs=len(clean))
    scores = (
        sample[sample["venue"].eq("NSE") & sample["date"].le(DESIGN_END) & sample["symbol"].isin(clean.columns)]
        .groupby("symbol")["ROC5_resid"]
        .mean()
    )
    weights = np.zeros(clean.shape[1])
    ranked = scores.reindex(clean.columns).dropna().sort_values(ascending=False)
    winners = ranked.index[: max(1, len(ranked) // 5)]
    for symbol in winners:
        weights[list(clean.columns).index(symbol)] = 1.0
    kept = {key: report[key] for key in ("names", "sessions", "q", "lambda_max", "lambda_plus", "eta", "participation_ratio", "signal_eigenvalues")}
    kept["eta"] = round(float(kept["eta"]), 3)
    kept["q"] = round(float(kept["q"]), 3)
    kept["lambda_max"] = round(float(kept["lambda_max"]), 3)
    kept["lambda_plus"] = round(float(kept["lambda_plus"]), 3)
    kept["participation_ratio"] = round(float(kept["participation_ratio"]), 2)
    kept["weight_on_signal_modes"] = round(signal_alignment(report, weights), 3)
    kept["fit_window"] = "design, one-day residual returns"
    return kept


def main() -> None:
    module = _loader()
    cache = OUT / "_residual_cache.pkl"
    if cache.exists():
        stored = pd.read_pickle(cache)
        panel, sample, quality, sample_meta = stored["panel"], stored["sample"], stored["quality"], stored["sample_meta"]
    else:
        panel, quality = module.load_panel()
        sample, sample_meta = module.research_frame(panel)
        pd.to_pickle(
            {"panel": panel, "sample": sample, "quality": quality, "sample_meta": sample_meta},
            cache,
        )
    sample = sample.copy()
    sample["log_value"] = np.log(sample["value"].where(sample["value"].gt(0)))
    sample = sample.join(cross_section_residuals(sample, ["ROC5", "label"], "log_value"))
    sample = sample.join(entry_buy_blocked(panel).rename("entry_buy_blocked"))
    tradable = sample["ROC5_resid"].notna() & sample["label"].notna() & ~sample["entry_buy_blocked"].fillna(True)
    pins_in = sample["ROC5_resid"].notna() & sample["label"].notna()
    books = {
        "pins_out_raw_return": long_only_path(sample, "ROC5_resid", "label", tradable),
        "pins_in_raw_return": long_only_path(sample, "ROC5_resid", "label", pins_in),
        "pins_out_size_neutral_return": long_only_path(sample, "ROC5_resid", "label_resid", tradable),
    }
    round_trip = delivery_round_trip(100_000, slippage_bps=10)["round_trip_bps"]
    ic_rows = []
    for venue, group in sample.groupby("venue"):
        group = group.copy()
        group["window"] = _window(group["date"]).to_numpy()
        for window, part in group.groupby("window"):
            measured = _mean_ic(part, "ROC5_resid", "label_resid")
            if measured:
                ic_rows.append({"venue": venue, "window": window, **measured})
    book_rows = []
    for name, path in books.items():
        for row in _book_summary(path, round_trip):
            book_rows.append({"book": name, **row})
    rmt = _rmt(panel, sample)
    ic_table = pd.DataFrame(ic_rows)
    book_table = pd.DataFrame(book_rows)
    ic_table.to_csv(OUT / "residual_ic.csv", index=False)
    book_table.to_csv(OUT / "long_only_book.csv", index=False)
    payload = {
        "ran_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hypothesis": "NSE EQ residual ROC5, long-only top quintile. Design is through 2026-10-31.",
        "trials_precommitted": 1,
        "bse": "replication, not a second search",
        "round_trip_bps": round(round_trip, 1),
        "hold_sessions": STEP,
        "quality_sessions": quality["sessions"],
        "sample_rows": sample_meta["rows_in_ic_sample"],
        "entry_pins_in_sample": int(sample["entry_buy_blocked"].fillna(False).sum()),
        "residual_ic": ic_rows,
        "long_only": book_rows,
        "rmt": rmt,
    }
    (OUT / "residual_book.json").write_text(json.dumps(payload, indent=2))
    print(ic_table.to_string(index=False))
    print(book_table.to_string(index=False))
    print(json.dumps(rmt, indent=2))


if __name__ == "__main__":
    main()
