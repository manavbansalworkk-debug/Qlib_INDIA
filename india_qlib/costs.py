"""Cash-delivery cost estimate. Statutory rates change. Check them before a live decision."""

from __future__ import annotations

# Delivery STT is charged on both sides. Intraday and F&O rates are different and are not this number.
STT_EACH_SIDE = 0.001
STAMP_BUY = 0.00015
EXCHANGE_SEBI_EACH_SIDE = 0.000035


def delivery_round_trip(notional: float, brokerage_inr: float = 0.0, slippage_bps: float = 10.0) -> dict:
    """Rupee cost to buy and sell `notional` of cash equity once each.

    `slippage_bps` is applied to each side. Brokerage is rupees per order, so two orders.
    """
    if notional <= 0:
        raise ValueError("notional must be positive")
    stt = notional * STT_EACH_SIDE * 2
    stamp = notional * STAMP_BUY
    exchange = notional * EXCHANGE_SEBI_EACH_SIDE * 2
    slip = notional * (slippage_bps / 1e4) * 2
    brokerage = brokerage_inr * 2
    total = stt + stamp + exchange + slip + brokerage
    return {
        "stt": stt,
        "stamp": stamp,
        "exchange": exchange,
        "slippage": slip,
        "brokerage": brokerage,
        "total": total,
        "round_trip_bps": total / notional * 1e4,
    }
