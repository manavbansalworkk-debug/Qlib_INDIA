# india-qlib

Cash-equity research for NSE and BSE. The loop follows Microsoft Qlib: a daily panel, features known at the close, a label that starts at the next open, a rank correlation, and a costed long-only book.

This is not a fork of [Qlib](https://github.com/microsoft/qlib) and it does not use the China CSI data. The Alpha158-style formulas (the candle features and ROC, moving average, and range position) are reimplemented here. Qlib is MIT-licensed.

The Nifty option books stay in QuantBot. This repo does not place orders.

## Run

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python scripts/run_india_qlib.py
PYTHONPATH=. python scripts/run_residual_book.py
```

Raw bhavcopies live in `data/india_qlib/raw/` and are not part of git. The scored tables next to that folder are.

The saved five-year window is 14 Dec 2021 through 11 Dec 2026. Residual ROC5 still ranks later returns after a size adjustment. The old long-only book replaces most names each rebalance, and the delivery-cost estimate is larger than a typical hold.

## Platform

The package also runs a Qlib-shaped paper loop on Indian cash:

- `build_dataset` adds the Alpha158-style features, the next-open label, and the next-open circuit pins.
- `walk_forward_scores` fits a linear score only on labels whose exit is already known.
- `topk_dropout` holds a fixed number of names and replaces at most a few. The default is 50 names and 5 replacements.
- `run_backtest` fills at the next open, refuses a pinned buy or sale, and charges delivery costs.
- `run_workflow` returns the rank correlation and the compounded paper wealth.

```bash
PYTHONPATH=. python scripts/run_platform.py
```

That command reads the last 80 saved NSE sessions. It does not download, and it does not place an order. Pass `--start` and `--end` as `YYYYMMDD` for another saved window. The neural-net zoo, China data, and live trading stay out.
