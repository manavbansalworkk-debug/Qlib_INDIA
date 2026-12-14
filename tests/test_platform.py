"""Platform rules on made-up bars. No download."""

import unittest

import numpy as np
import pandas as pd

from india_qlib.backtest import run_backtest
from india_qlib.dataset import FEATURE_COLUMNS, build_dataset
from india_qlib.limits import open_sell_blocked
from india_qlib.model import RidgeScore, label_known_before, walk_forward_scores
from india_qlib.strategy import topk_dropout
from india_qlib.workflow import run_workflow


def _panel(days: int = 90, names: int = 12) -> pd.DataFrame:
    rows = []
    dates = pd.bdate_range("2024-01-01", periods=days)
    for n in range(names):
        price = 40.0 + n
        for i, day in enumerate(dates):
            prev = price
            price = price * (1.01 if (i + n) % 3 else 0.99)
            rows.append(
                {
                    "date": day,
                    "venue": "NSE",
                    "symbol": f"N{n:02d}",
                    "series": "EQ",
                    "open": prev,
                    "high": max(prev, price) + 0.2,
                    "low": min(prev, price) - 0.2,
                    "close": price,
                    "prev_close": prev,
                    "volume": 20_000 + 10 * n + i,
                    "value": 2_000_000.0,
                    "isin": f"INE{n:03d}",
                }
            )
    return pd.DataFrame(rows)


class PlatformTests(unittest.TestCase):
    def test_label_cutoff_leaves_the_exit_session_outside_the_fit(self):
        sessions = list(pd.bdate_range("2024-01-01", periods=10))
        cutoff = label_known_before(sessions[8], sessions, horizon=5)
        self.assertEqual(cutoff, sessions[2])

    def test_later_bars_do_not_change_an_earlier_score(self):
        short = build_dataset(_panel(70))
        long = build_dataset(_panel(80))
        early = walk_forward_scores(short, FEATURE_COLUMNS, min_train_days=20, retrain_every=10)
        later = walk_forward_scores(long, FEATURE_COLUMNS, min_train_days=20, retrain_every=10)
        day = short["date"].drop_duplicates().sort_values().iloc[45]
        left = short.loc[short["date"].eq(day), ["symbol"]].assign(score=early.loc[short["date"].eq(day)].to_numpy())
        right = long.loc[long["date"].eq(day), ["symbol"]].assign(score=later.loc[long["date"].eq(day)].to_numpy())
        merged = left.merge(right, on="symbol")
        self.assertGreater(merged["score_x"].notna().sum(), 0)
        np.testing.assert_allclose(merged["score_x"], merged["score_y"], rtol=1e-8, atol=1e-8)

    def test_dropout_replaces_at_most_the_cap(self):
        scores = pd.Series({f"N{i}": float(i) for i in range(8)})
        held = {"N0", "N1", "N7"}
        book, drops, buys = topk_dropout(held, scores, topk=3, n_drop=1)
        self.assertEqual(len(drops), 1)
        self.assertEqual(len(buys), 1)
        self.assertEqual(len(book), 3)
        self.assertIn("N0", drops)
        self.assertNotIn("N1", drops)

    def test_a_repeated_symbol_does_not_break_the_book(self):
        scores = pd.Series([1.0, 4.0, 2.0, 3.0], index=["N0", "N0", "N1", "N2"])
        book, drops, buys = topk_dropout({"N1", "N2"}, scores, topk=2, n_drop=1)
        self.assertEqual(len(book), 2)
        self.assertLessEqual(len(drops), 1)
        self.assertLessEqual(len(buys), 1)

    def test_a_locked_sale_stays_in_the_book(self):
        scores = pd.Series({f"N{i}": float(i) for i in range(6)})
        held = {"N0", "N4", "N5"}
        book, drops, _buys = topk_dropout(held, scores, topk=3, n_drop=2, can_sell={"N4", "N5"})
        self.assertIn("N0", book)
        self.assertNotIn("N0", drops)

    def test_lower_open_pin_blocks_the_sale(self):
        panel = pd.DataFrame(
            {
                "open": [95.0],
                "high": [95.1],
                "low": [95.0],
                "close": [95.0],
                "prev_close": [100.0],
            }
        )
        self.assertTrue(bool(open_sell_blocked(panel).iloc[0]))

    def test_costs_cut_the_paper_wealth(self):
        panel = _panel(70, names=8)
        sample = build_dataset(panel)
        scores = walk_forward_scores(sample, FEATURE_COLUMNS, min_train_days=15, retrain_every=10)
        path = run_backtest(sample, scores, topk=3, n_drop=1)
        self.assertFalse(path.empty)
        self.assertLess(path["wealth"].iloc[-1], float((1.0 + path["gross"]).prod()) + 1e-12)
        self.assertTrue((path["dropped"] <= 1).all())

    def test_duplicate_prints_do_not_block_every_buy(self):
        panel = _panel(40, names=6)
        panel = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
        sample = build_dataset(panel)
        day = sample["date"].drop_duplicates().sort_values().iloc[25]
        today = sample[sample["date"].eq(day)]
        blocked = int(today["entry_buy_blocked"].fillna(False).sum())
        self.assertLess(blocked, len(today) // 2)
        self.assertEqual(int(sample.duplicated(["venue", "symbol", "date"]).sum()), 0)

    def test_workflow_report_has_net_wealth(self):
        result = run_workflow(_panel(70, names=8), topk=3, n_drop=1, min_train_days=15)
        self.assertIn("net_wealth", result["report"])
        self.assertGreater(result["sample_rows"], 0)

    def test_ridge_ignores_a_row_it_was_not_fit_on(self):
        model = RidgeScore().fit(np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 1.0, 2.0]))
        first = model.predict(np.array([[1.5]]))
        model.predict(np.array([[100.0]]))
        second = model.predict(np.array([[1.5]]))
        np.testing.assert_allclose(first, second)
