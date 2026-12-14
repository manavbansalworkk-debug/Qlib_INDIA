"""Summaries of a paper path. Wealth is compounded. These are not a forecast."""

from __future__ import annotations

import pandas as pd

from india_qlib.ic import daily_spearman


def summarize(frame: pd.DataFrame, scores: pd.Series, path: pd.DataFrame) -> dict:
    scored = frame.copy()
    scored["score"] = scores.reindex(scored.index)
    daily = daily_spearman(scored.dropna(subset=["score", "label"]), "score", "label", min_names=20)
    ic = None if daily.empty else float(daily["ic"].mean())
    if path.empty:
        return {"days": 0, "ic": ic}
    return {
        "days": int(len(path)),
        "ic": None if ic is None else round(ic, 4),
        "ic_days": int(len(daily)),
        "mean_names": round(float(path["names"].mean()), 1),
        "mean_dropped": round(float(path["dropped"].mean()), 2),
        "gross_wealth": round(float((1.0 + path["gross"]).prod()), 4),
        "net_wealth": round(float(path["wealth"].iloc[-1]), 4),
        "mean_cost_bps": round(float(path["cost"].mean()) * 1e4, 1),
        "blocked_buys": int(path["blocked_buys"].sum()),
        "blocked_sells": int(path["blocked_sells"].sum()),
    }
