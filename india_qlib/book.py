"""Long-only top quintile versus the equal-weight set of names that could be bought."""

from __future__ import annotations

import pandas as pd


def long_only_path(
    frame: pd.DataFrame,
    signal: str,
    label: str,
    tradable: pd.Series,
    quintiles: int = 5,
    min_names: int = 50,
) -> pd.DataFrame:
    """One row per venue and session.

    Excess is the top quintile's mean label minus the mean label of every tradable name.
    `replaced` is the fraction of the previous session's book that is no longer held.
    High `signal` is the side that is bought.
    """
    rows = []
    previous: dict[str, set[str]] = {}
    held = frame.loc[tradable].sort_values(["venue", "date"])
    for (venue, day), group in held.groupby(["venue", "date"], sort=True):
        pair = group[[signal, label, "symbol"]].dropna()
        if len(pair) < min_names:
            continue
        buckets = pd.qcut(pair[signal], quintiles, labels=False, duplicates="drop")
        if buckets.nunique() < quintiles:
            continue
        members = set(pair.loc[buckets == buckets.max(), "symbol"])
        prior = previous.get(venue)
        replaced = None if not prior else 1 - len(members & prior) / len(prior)
        previous[venue] = members
        top = pair.loc[buckets == buckets.max(), label]
        rows.append(
            {
                "venue": venue,
                "date": day,
                "excess": float(top.mean() - pair[label].mean()),
                "top_mean": float(top.mean()),
                "universe_mean": float(pair[label].mean()),
                "names": int(len(pair)),
                "top_count": int(len(members)),
                "replaced": replaced,
                "members": members,
            }
        )
    return pd.DataFrame(rows)


def held_every(path: pd.DataFrame, step: int) -> pd.DataFrame:
    """Keep every `step`th session and measure replacement against the previous kept book."""
    if step < 1:
        raise ValueError("step must be at least 1")
    kept_rows = []
    for venue, group in path.groupby("venue", sort=False):
        ordered = group.sort_values("date").reset_index(drop=True)
        held = ordered.iloc[::step]
        prior = None
        for _, row in held.iterrows():
            members = row["members"]
            replaced = None if prior is None else 1 - len(members & prior) / len(prior)
            prior = members
            kept = row.drop(labels=["replaced"]).copy()
            kept["replaced"] = replaced
            kept_rows.append(kept)
    return pd.DataFrame(kept_rows)
