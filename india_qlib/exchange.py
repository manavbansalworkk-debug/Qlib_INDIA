"""Cash delivery costs for one side. Statutory rates change. This is an estimate."""

from __future__ import annotations

from india_qlib.costs import EXCHANGE_SEBI_EACH_SIDE, STAMP_BUY, STT_EACH_SIDE


def side_rates(slippage_bps: float = 10.0) -> dict[str, float]:
    slip = slippage_bps / 1e4
    return {
        "buy": STT_EACH_SIDE + STAMP_BUY + EXCHANGE_SEBI_EACH_SIDE + slip,
        "sell": STT_EACH_SIDE + EXCHANGE_SEBI_EACH_SIDE + slip,
    }


def turnover_cost(sold_weight: float, bought_weight: float, slippage_bps: float = 10.0) -> float:
    rates = side_rates(slippage_bps)
    return sold_weight * rates["sell"] + bought_weight * rates["buy"]
