# India Qlib platform implementation

## Files

- `india_qlib/dataset.py` — panel to features, label, and circuit blocks.
- `india_qlib/model.py` — ridge score and walk-forward predictions with an embargo.
- `india_qlib/strategy.py` — top-k book with a dropout cap.
- `india_qlib/exchange.py` — next-open fills, circuit refusals, delivery costs.
- `india_qlib/backtest.py` — paper loop from scores to wealth.
- `india_qlib/report.py` — IC, turnover, wealth, blocked counts.
- `india_qlib/workflow.py` — one function that runs the pieces on a panel.
- `scripts/run_platform.py` — reads cached bars only. Does not download unless asked.
- `tests/test_platform.py` — synthetic bars.

## Tasks

1. Write failing tests for embargo, dropout, circuit refusal, and cost.
2. Implement the modules until those tests pass.
3. Run `python -m unittest discover -s tests -q`.
