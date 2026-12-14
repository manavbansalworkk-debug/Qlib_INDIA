"""Paper book. The score is known at the close. The trade is the next open.

A buy whose next open is an upper circuit is skipped. A sale whose next open
is a lower circuit is refused and the name stays. Returns are open to the
following open. Nothing here places an order.
"""

from __future__ import annotations

import pandas as pd

from india_qlib.exchange import turnover_cost
from india_qlib.strategy import topk_dropout


def run_backtest(
    frame: pd.DataFrame,
    scores: pd.Series,
    topk: int = 50,
    n_drop: int = 5,
    slippage_bps: float = 10.0,
) -> pd.DataFrame:
    work = frame.copy()
    work["score"] = scores.reindex(work.index)
    sessions = list(pd.Index(work["date"]).drop_duplicates().sort_values())
    held: set[str] = set()
    wealth = 1.0
    rows = []
    opens = work.pivot_table(index="date", columns="symbol", values="open", aggfunc="last")
    for index, day in enumerate(sessions[:-2]):
        today = work[work["date"].eq(day)]
        score = today.set_index("symbol")["score"]
        buy_block = set(today.loc[today["entry_buy_blocked"].fillna(False), "symbol"])
        sell_block = set(today.loc[today["entry_sell_blocked"].fillna(False), "symbol"])
        can_buy = set(score.dropna().index) - buy_block
        can_sell = set(held) - sell_block
        new_held, drops, buys = topk_dropout(held, score, topk, n_drop, can_sell, can_buy)
        entry = sessions[index + 1]
        exit_ = sessions[index + 2]
        if entry not in opens.index or exit_ not in opens.index or not new_held:
            held = new_held
            continue
        rets = []
        for name in new_held:
            start = opens.at[entry, name] if name in opens.columns else None
            end = opens.at[exit_, name] if name in opens.columns else None
            if pd.notna(start) and pd.notna(end) and start > 0:
                rets.append(end / start - 1)
        if not rets:
            held = new_held
            continue
        gross = float(sum(rets) / len(rets))
        sold_weight = (len(drops) / len(held)) if held else 0.0
        bought_weight = (len(buys) / len(new_held)) if new_held else 0.0
        cost = turnover_cost(sold_weight, bought_weight, slippage_bps)
        net = gross - cost
        wealth *= 1.0 + net
        rows.append(
            {
                "date": day,
                "entry": entry,
                "names": len(new_held),
                "dropped": len(drops),
                "bought": len(buys),
                "sold_weight": sold_weight,
                "bought_weight": bought_weight,
                "gross": gross,
                "cost": cost,
                "net": net,
                "wealth": wealth,
                "blocked_buys": len(buy_block),
                "blocked_sells": len(sell_block & held),
            }
        )
        held = new_held
    return pd.DataFrame(rows)
