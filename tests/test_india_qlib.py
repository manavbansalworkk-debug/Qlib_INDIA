"""Indian cross-section: factors stay causal, a circuit pin is not a fill."""

import unittest

import pandas as pd

from india_qlib.bhav import from_bhav, liquid_mask
from india_qlib.costs import delivery_round_trip
from india_qlib.factors import alpha_features
from india_qlib.ic import daily_spearman
from india_qlib.labels import forward_open_return
from india_qlib.limits import circuit_flags


def _walk(symbol: str, start: float, days: int = 30) -> pd.DataFrame:
    rows = []
    price = start
    for i in range(days):
        prev = price
        price = price * (1.01 if i % 2 == 0 else 0.995)
        rows.append(
            {
                "TradDt": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i),
                "FinInstrmTp": "STK",
                "TckrSymb": symbol,
                "SctySrs": "EQ",
                "OpnPric": prev,
                "HghPric": max(prev, price),
                "LwPric": min(prev, price),
                "ClsPric": price,
                "PrvsClsgPric": prev,
                "TtlTradgVol": 1000 + i,
                "TtlTrfVal": price * (1000 + i),
            }
        )
    return pd.DataFrame(rows)


class IndiaQlibTests(unittest.TestCase):
    def test_old_nse_header_maps_onto_the_same_panel(self):
        raw = pd.DataFrame(
            [
                {
                    "SYMBOL": "AAA",
                    "SERIES": "EQ",
                    "OPEN": 10,
                    "HIGH": 11,
                    "LOW": 9,
                    "CLOSE": 10.5,
                    "LAST": 10.5,
                    "PREVCLOSE": 10,
                    "TOTTRDQTY": 1000,
                    "TOTTRDVAL": 2_000_000,
                    "TIMESTAMP": "03-JAN-2022",
                    "ISIN": "INE000000000",
                }
            ]
        )
        panel = from_bhav(raw, "NSE")
        self.assertEqual(panel.loc[0, "symbol"], "AAA")
        self.assertEqual(panel.loc[0, "series"], "EQ")
        self.assertEqual(str(panel.loc[0, "date"].date()), "2022-01-03")
        self.assertTrue(bool(liquid_mask(panel).iloc[0]))

    def test_bhav_keeps_stocks_and_drops_a_blank_close(self):
        raw = _walk("AAA", 100)
        raw.loc[0, "ClsPric"] = 0
        etf = raw.iloc[[1]].copy()
        etf["FinInstrmTp"] = "ETF"
        panel = from_bhav(pd.concat([raw, etf], ignore_index=True), "nse")
        self.assertTrue((panel["venue"] == "NSE").all())
        self.assertNotIn(pd.Timestamp("2026-01-01"), set(panel["date"]))
        self.assertEqual(len(panel), 29)
        self.assertTrue(liquid_mask(panel).all())

    def test_features_ignore_future_rows(self):
        panel = from_bhav(pd.concat([_walk("AAA", 100), _walk("BBB", 50)], ignore_index=True), "NSE")
        full = alpha_features(panel)
        cut = panel[panel["date"] <= "2026-01-20"]
        early = alpha_features(cut)
        key = ["symbol", "date"]
        merged = early.merge(full, on=key, suffixes=("_e", "_f"))
        for col in ("KMID", "ROC5", "MA5", "STD5", "RSV20"):
            got = merged[[f"{col}_e", f"{col}_f"]].dropna()
            self.assertGreater(len(got), 0)
            self.assertTrue((got[f"{col}_e"] - got[f"{col}_f"]).abs().max() < 1e-12)

    def test_label_uses_later_opens(self):
        panel = from_bhav(_walk("AAA", 100, days=8), "NSE")
        label = forward_open_return(panel, horizon=1)
        # Buy tomorrow's open, sell the open after that. First row open path is 100 then 101.
        self.assertAlmostEqual(label.iloc[0], panel["open"].iloc[2] / panel["open"].iloc[1] - 1)
        self.assertTrue(pd.isna(label.iloc[-1]))
        self.assertTrue(pd.isna(label.iloc[-2]))

    def test_upper_lock_blocks_the_buy(self):
        raw = _walk("LOCK", 100, days=3)
        raw.loc[1, ["OpnPric", "HghPric", "LwPric", "ClsPric", "PrvsClsgPric"]] = [100, 105, 104.9, 105, 100]
        flags = circuit_flags(from_bhav(raw, "BSE"))
        self.assertTrue(bool(flags.loc[1, "buy_blocked"]))
        self.assertFalse(bool(flags.loc[1, "sell_blocked"]))

    def test_lower_lock_blocks_the_sell(self):
        raw = _walk("LOCK", 100, days=3)
        raw.loc[1, ["OpnPric", "HghPric", "LwPric", "ClsPric", "PrvsClsgPric"]] = [100, 95.1, 95, 95, 100]
        flags = circuit_flags(from_bhav(raw, "BSE"))
        self.assertTrue(bool(flags.loc[1, "sell_blocked"]))
        self.assertFalse(bool(flags.loc[1, "buy_blocked"]))

    def test_perfect_score_has_ic_one(self):
        frames = []
        for i, symbol in enumerate("ABCDE"):
            walk = _walk(symbol, 20 + i, days=6)
            # Different drift per name so the cross-section is not a constant.
            tilt = [(1.01 ** i) ** n for n in range(len(walk))]
            walk["OpnPric"] = walk["OpnPric"] * tilt
            frames.append(walk)
        panel = from_bhav(pd.concat(frames, ignore_index=True), "NSE")
        panel = panel.copy()
        panel["label"] = forward_open_return(panel, horizon=1)
        panel["score"] = panel["label"]
        report = daily_spearman(panel.dropna(subset=["label"]), "score", "label", min_names=5)
        self.assertFalse(report.empty)
        self.assertAlmostEqual(report["ic"].iloc[0], 1.0)

    def test_delivery_cost_is_both_sides(self):
        cost = delivery_round_trip(100_000, brokerage_inr=0, slippage_bps=0)
        # 10 bps STT each side plus stamp on the buy plus a small exchange charge.
        self.assertGreater(cost["round_trip_bps"], 20)
        self.assertLess(cost["round_trip_bps"], 25)


if __name__ == "__main__":
    unittest.main()
