"""Hold a fixed number of names and replace only a few of them.

This is the Qlib top-k dropout rule, written for a long-only cash book.
A name that cannot be sold stays, even if its score is poor.
"""

from __future__ import annotations

import pandas as pd


def topk_dropout(
    held: set[str],
    scores: pd.Series,
    topk: int = 50,
    n_drop: int = 5,
    can_sell: set[str] | None = None,
    can_buy: set[str] | None = None,
) -> tuple[set[str], list[str], list[str]]:
    if topk < 1 or n_drop < 0:
        raise ValueError("topk must be positive and n_drop cannot be negative")
    clean = scores.dropna()
    if clean.index.has_duplicates:
        clean = clean.groupby(level=0).last()
    ranked = clean.sort_values(ascending=False)
    leaders = set(ranked.index[:topk])
    sellable = set(held) if can_sell is None else set(can_sell)
    buyable = set(ranked.index) if can_buy is None else set(can_buy)
    locked = {name for name in held if name not in sellable}
    free = [name for name in held if name in sellable]
    free.sort(key=lambda name: float(ranked.get(name, float("-inf"))))
    drops = []
    for name in free:
        if len(drops) >= n_drop:
            break
        remaining = len(held) - len(drops)
        if name not in leaders or remaining > topk:
            drops.append(name)
    kept = (set(held) - set(drops)) | locked
    slots = max(topk - len(kept), 0)
    buys = []
    for name in ranked.index:
        if len(buys) >= slots:
            break
        if name in kept or name not in buyable:
            continue
        buys.append(name)
    return kept | set(buys), drops, buys
