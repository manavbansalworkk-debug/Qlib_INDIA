"""One cross-sectional Spearman IC per session."""

from __future__ import annotations

import pandas as pd


def daily_spearman(frame: pd.DataFrame, signal: str, label: str, min_names: int = 30) -> pd.DataFrame:
    rows = []
    for day, group in frame.groupby("date", sort=True):
        pair = group[[signal, label]].dropna()
        if len(pair) < min_names:
            continue
        if pair[signal].nunique() < 2 or pair[label].nunique() < 2:
            continue
        ic = pair[signal].corr(pair[label], method="spearman")
        rows.append({"date": day, "ic": ic, "names": len(pair)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["ic_mean"] = out["ic"].mean()
    std = out["ic"].std(ddof=0)
    out["icir"] = out["ic_mean"] / std if std else float("nan")
    return out
