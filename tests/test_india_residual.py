"""Residual ROC, the long-only book, and the Marchenko-Pastur edge."""

import unittest

import numpy as np
import pandas as pd

from india_qlib.book import held_every, long_only_path
from india_qlib.limits import entry_buy_blocked
from india_qlib.residual import cross_section_residuals
from india_qlib.rmt import (
    balanced_returns,
    marchenko_pastur_edges,
    noise_excess,
    participation_ratio,
    signal_alignment,
    squared_cosine,
)


class ResidualTests(unittest.TestCase):
    def test_size_slope_is_removed_inside_the_day(self):
        rows = []
        for day, scale in (("2026-07-01", 1.0), ("2026-07-02", 5.0)):
            for name in range(40):
                size = name / 10
                rows.append(
                    {
                        "venue": "NSE",
                        "date": pd.Timestamp(day),
                        "symbol": f"S{name}",
                        "log_value": size,
                        "score": scale * size + 0.01 * name,
                        "label": 3 * size,
                    }
                )
        frame = pd.DataFrame(rows)
        resid = cross_section_residuals(frame, ["score", "label"], "log_value", min_names=20, winsor=0)
        joined = frame.join(resid)
        day = joined[joined["date"] == "2026-07-01"]
        self.assertLess(float(day["label_resid"].abs().max()), 1e-8)
        later = joined[joined["date"] == "2026-07-02"]["score_resid"]
        # A bigger size slope the next day must not change the first day's fit.
        refit = cross_section_residuals(frame.iloc[:40], ["score", "label"], "log_value", min_names=20, winsor=0)
        self.assertTrue(np.allclose(joined["score_resid"].iloc[:40], refit["score_resid"], equal_nan=True))
        self.assertFalse(later.isna().all())

    def test_open_pin_blocks_the_signal_day_entry(self):
        panel = pd.DataFrame(
            [
                ["2026-07-01", "NSE", "AAA", 100, 101, 99, 100, 100],
                ["2026-07-02", "NSE", "AAA", 105, 105, 105, 105, 100],
            ],
            columns=["date", "venue", "symbol", "open", "high", "low", "close", "prev_close"],
        )
        panel["date"] = pd.to_datetime(panel["date"])
        blocked = entry_buy_blocked(panel)
        self.assertTrue(bool(blocked.iloc[0]))
        self.assertTrue(pd.isna(blocked.iloc[1]))


class BookTests(unittest.TestCase):
    def test_top_score_beats_the_universe_and_replacement_is_one(self):
        rows = []
        for day in range(6):
            for name in range(20):
                rows.append(
                    {
                        "venue": "NSE",
                        "date": pd.Timestamp("2026-07-01") + pd.Timedelta(days=day),
                        "symbol": f"S{name}",
                "score": (name + day * 4) % 20,
                "label": (name + day * 4) % 20,
                    }
                )
        frame = pd.DataFrame(rows)
        path = long_only_path(frame, "score", "label", pd.Series(True, index=frame.index), quintiles=5, min_names=10)
        self.assertGreater(path["excess"].mean(), 0)
        self.assertTrue((path["replaced"].dropna() > 0.5).all())
        held = held_every(path, step=5)
        self.assertEqual(len(held), 2)


class RmtTests(unittest.TestCase):
    def test_edge_at_q_equals_one(self):
        lower, upper = marchenko_pastur_edges(100, 100)
        self.assertAlmostEqual(lower, 0.0)
        self.assertAlmostEqual(upper, 4.0)

    def test_participation_of_a_flat_mode_is_the_name_count(self):
        names = 10
        self.assertAlmostEqual(participation_ratio(np.ones(names)), names)

    def test_a_common_factor_clears_the_bulk(self):
        rng = np.random.default_rng(0)
        sessions, names = 200, 30
        factor = rng.normal(size=sessions)
        noise = rng.normal(scale=0.4, size=(sessions, names))
        returns = pd.DataFrame(np.outer(factor, np.ones(names)) + noise)
        clean = balanced_returns(returns, max_names=30)
        centered = clean - clean.mean()
        scaled = centered / centered.std(ddof=1)
        report = noise_excess(np.corrcoef(scaled.to_numpy(), rowvar=False), n_obs=len(clean))
        self.assertGreater(report["eta"], 0)
        weights = np.zeros(clean.shape[1])
        weights[:6] = 1
        self.assertGreater(signal_alignment(report, weights), 0)
        self.assertAlmostEqual(squared_cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])), 1.0)


if __name__ == "__main__":
    unittest.main()
