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

The saved window is 1 Jul 2026 through 11 Dec 2026. Residual ROC5 still ranks next-week returns after a size adjustment. The long-only book replaces most names each rebalance, and the delivery-cost estimate is larger than the gross excess.
