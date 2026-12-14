# India Qlib platform

Approved 14 Dec 2026.

india-qlib becomes a research platform for NSE and BSE cash. It follows Qlib's loop and keeps the Indian rules from the earlier study.

## In scope

- Data: official bhavcopies already supported by `from_bhav`. No Yahoo dump and no CSI files.
- Features: the Alpha158-style columns from `alpha_features`, known at the close.
- Label: next open to the open `horizon` sessions later.
- Model: a linear score fit only on sessions whose label is already known. The embargo is at least `horizon` sessions.
- Book: hold `topk` names. Each rebalance, replace at most `n_drop` names. Default 50 and 5.
- Exchange: fill at the next open. An upper-circuit open cannot be bought. A lower-circuit open cannot be sold. Delivery costs apply to the traded notional.
- Report: rank IC, turnover, gross wealth, net wealth, blocked buys, blocked sells.
- Refinements kept: size residual, circuit flags, walk-forward.

## Out of scope

China data, the neural-net zoo, reinforcement learning, minute bars, and any order.

## Check

Unit tests on synthetic bars. The five-year download is not rerun.
