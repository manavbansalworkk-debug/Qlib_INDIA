"""Wire the Indian cash loop. The caller supplies the panel. This does not download."""

from __future__ import annotations

import pandas as pd

from india_qlib.backtest import run_backtest
from india_qlib.dataset import FEATURE_COLUMNS, build_dataset
from india_qlib.model import walk_forward_scores
from india_qlib.report import summarize


def run_workflow(
    panel: pd.DataFrame,
    horizon: int = 5,
    topk: int = 50,
    n_drop: int = 5,
    min_train_days: int = 40,
) -> dict:
    sample = build_dataset(panel, horizon=horizon)
    print(f"dataset {len(sample)} rows", flush=True)
    scores = walk_forward_scores(
        sample,
        FEATURE_COLUMNS,
        horizon=horizon,
        min_train_days=min_train_days,
    )
    print(f"scores {int(scores.notna().sum())}", flush=True)
    path = run_backtest(sample, scores, topk=topk, n_drop=n_drop)
    return {"sample_rows": int(len(sample)), "path": path, "report": summarize(sample, scores, path)}
