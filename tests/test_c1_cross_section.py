"""C1: クロスセクションは raw_return_pct の市場中立スプレッドを再現する。"""
from __future__ import annotations

import datetime as dt
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyze_predlog import analyze, cross_section_spreads, tstat
from llm_daily_loop import (
    COLS, ET, cost_net, fill_raw_returns, is_nyse_session, nyse_full_holidays,
    read_log, score_rows, write_log,
)

ORIGINAL_COLS = [
    "pred_id", "predict_date_jst", "session_date", "market", "ticker", "corr_bucket",
    "strategy_tag", "lean", "score", "direction", "entry_ref", "target_pct", "stop_pct",
    "horizon", "confidence", "catalyst_type", "regime", "thesis", "status",
    "actual_open", "actual_close", "return_pct", "net_return_pct", "hit",
    "exit_reason", "notes",
]


def row(**kw):
    base = {c: "" for c in COLS}
    base.update(kw)
    return base


def _easter_guard():
    from llm_daily_loop import _easter_sunday
    return _easter_sunday(2026) - dt.timedelta(days=2)


def daily_frame(dates, opens, closes):
    return pd.DataFrame({"Open": opens, "Close": closes}, index=list(dates))


class CrossSectionTests(unittest.TestCase):
    def test_known_spread_uses_raw_and_includes_flat(self):
        # day1: up mean +2, down mean -1, spread +3. flat 行も入る。
        # return_pct は符号反転のゴミ。これを使うとスプレッドが壊れる。
        rows = [
            row(session_date="2026-01-05", lean="up", score="0.70", direction="flat",
                raw_return_pct="+1.00", return_pct="+9.00"),
            row(session_date="2026-01-05", lean="up", score="0.80", direction="up",
                raw_return_pct="+3.00", return_pct="+3.00"),
            row(session_date="2026-01-05", lean="down", score="0.70", direction="down",
                raw_return_pct="-1.00", return_pct="+1.00"),
            row(session_date="2026-01-06", lean="up", score="0.90", direction="up",
                raw_return_pct="+2.00", return_pct="+2.00"),
            row(session_date="2026-01-06", lean="down", score="0.65", direction="flat",
                raw_return_pct="+1.00", return_pct=""),
            # 生リターンが無い行、lean が無い行は除外
            row(session_date="2026-01-05", lean="down", score="0.90", direction="down",
                raw_return_pct="", return_pct="-5.00"),
            row(session_date="2026-01-05", lean="", score="0.90", direction="flat",
                raw_return_pct="+4.00"),
            row(session_date="2026-01-05", lean="up", score="", direction="flat",
                raw_return_pct="+8.00"),
        ]
        spreads = cross_section_spreads(rows)
        self.assertEqual(spreads, [3.0, 1.0])
        self.assertAlmostEqual(sum(spreads) / len(spreads), 2.0)
        self.assertGreater(tstat(spreads), 0)

    def test_tstat_zero_dispersion_stays_zero(self):
        # 判定基準に使う t。ばらつき 0 と n<2 は 0.0 のまま（無限大や NaN にしない）。
        self.assertEqual(tstat([2.0, 2.0, 2.0]), 0.0)
        self.assertEqual(tstat([2.0]), 0.0)
        self.assertEqual(tstat([]), 0.0)

    def test_all_flat_still_prints_cross_section_once(self):
        rows = []
        for day in ("2026-03-02", "2026-03-03"):
            rows.append(row(session_date=day, horizon="1d", lean="up", score="0.40",
                            direction="flat", raw_return_pct="+1.00"))
            rows.append(row(session_date=day, horizon="1d", lean="down", score="0.40",
                            direction="flat", raw_return_pct="-1.00"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            analyze(rows, "all-flat")
        text = buf.getvalue()
        self.assertIn("採点済みトレードなし", text)
        self.assertIn("独立セッションが 0 日しかない。判定には30日以上必要。", text)
        self.assertEqual(text.count("long-short スプレッド"), 1)
        self.assertIn("平均 +2.000%", text)
        self.assertIn("t=+0.00", text)
        self.assertIn("(n=2日)", text)
        self.assertIn("プラスの日: 2/2", text)
        self.assertNotIn("■ 1. トレード単位", text)

    def test_cols_append_only(self):
        self.assertEqual(COLS[:26], ORIGINAL_COLS)
        self.assertEqual(COLS[26], "raw_return_pct")
        self.assertEqual(len(COLS), 27)


class ScoreRowsTests(unittest.TestCase):
    def test_down_raw_is_not_sign_flipped_and_bracket_still_stops(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 6, 11, 0, tzinfo=ET)
        daily = {"AAA": daily_frame([day], [100.0], [103.0])}
        # 寄り 100、安値 99 で stop（-0.8%）に先に触れる。引けは 103。
        idx = pd.DatetimeIndex([
            dt.datetime(2026, 1, 5, 10, 0, tzinfo=ZoneInfo("America/New_York")),
            dt.datetime(2026, 1, 5, 15, 45, tzinfo=ZoneInfo("America/New_York")),
        ])
        intr = pd.DataFrame(
            {"Open": [100.0, 99.5], "High": [100.4, 103.2],
             "Low": [99.0, 99.4], "Close": [99.5, 103.0]},
            index=idx,
        )
        bet = row(pred_id="2026-01-05-AAA-1d", session_date="2026-01-05", ticker="AAA",
                  lean="up", score="0.80", direction="up", horizon="1d", status="open",
                  target_pct="+1.2", stop_pct="-0.8")
        score_rows([bet], daily, {"AAA": intr}, now_et=now)
        self.assertEqual(bet["status"], "closed")
        self.assertEqual(bet["return_pct"], "-0.80")
        self.assertEqual(bet["exit_reason"], "stop")
        self.assertEqual(bet["raw_return_pct"], "+3.00")
        self.assertAlmostEqual(cost_net(-0.80), float(bet["net_return_pct"]))

    def test_down_close_return_pct_stays_sign_flipped(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 6, 11, 0, tzinfo=ET)
        daily = {"BBB": daily_frame([day], [100.0], [97.0])}
        bet = row(pred_id="2026-01-05-BBB-1d", session_date="2026-01-05", ticker="BBB",
                  lean="down", score="0.70", direction="down", horizon="1d", status="open",
                  target_pct="+1.2", stop_pct="-0.8")
        score_rows([bet], daily, {}, now_et=now)
        self.assertEqual(bet["return_pct"], "+3.00")
        self.assertEqual(bet["raw_return_pct"], "-3.00")
        self.assertEqual(bet["status"], "closed")

    def test_flat_gets_raw_only(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 6, 11, 0, tzinfo=ET)
        daily = {"CCC": daily_frame([day], [50.0], [51.0])}
        flat = row(pred_id="2026-01-05-CCC-1d", session_date="2026-01-05", ticker="CCC",
                   lean="down", score="0.40", direction="flat", horizon="1d", status="open")
        n = score_rows([flat], daily, {}, now_et=now)
        self.assertEqual(n, 0)
        self.assertEqual(flat["status"], "open")
        self.assertEqual(flat["return_pct"], "")
        self.assertEqual(flat["hit"], "")
        self.assertEqual(flat["raw_return_pct"], "+2.00")

    def test_missing_lean_is_not_filled_or_scored(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 6, 11, 0, tzinfo=ET)
        daily = {"DDD": daily_frame([day], [10.0], [11.0])}
        blank = row(pred_id="2026-01-05-DDD-1d", session_date="2026-01-05", ticker="DDD",
                    lean="", score="", direction="flat", horizon="1d", status="open")
        score_rows([blank], daily, {}, now_et=now)
        self.assertEqual(blank["lean"], "")
        self.assertEqual(blank["score"], "")
        self.assertEqual(blank["raw_return_pct"], "")
        self.assertEqual(blank["status"], "open")

    def test_holiday_and_weekend_bars_are_not_written(self):
        labor = dt.date(2026, 9, 7)       # Labor Day
        saturday = dt.date(2026, 9, 5)
        now = dt.datetime(2026, 9, 8, 11, 0, tzinfo=ET)
        self.assertIn(labor, nyse_full_holidays(2026))
        self.assertFalse(is_nyse_session(labor))
        self.assertFalse(is_nyse_session(saturday))
        self.assertTrue(is_nyse_session(dt.date(2026, 7, 16)))
        self.assertIn(dt.date(2026, 7, 3), nyse_full_holidays(2026))  # July 4 is Saturday
        self.assertEqual(_easter_guard(), dt.date(2026, 4, 3))
        daily = {
            "HOL": daily_frame([labor], [100.0], [110.0]),
            "WKE": daily_frame([saturday], [100.0], [110.0]),
        }
        hol = row(session_date="2026-09-07", ticker="HOL", lean="up", score="0.80",
                  direction="flat", horizon="1d", status="open")
        wk = row(session_date="2026-09-05", ticker="WKE", lean="down", score="0.80",
                 direction="flat", horizon="1d", status="open")
        n = fill_raw_returns([hol, wk], daily, now)
        self.assertEqual(n, 0)
        self.assertEqual(hol["raw_return_pct"], "")
        self.assertEqual(wk["raw_return_pct"], "")

    def test_three_day_exit_before_close_stays_blank(self):
        days = [dt.date(2026, 1, 5), dt.date(2026, 1, 6), dt.date(2026, 1, 7)]
        now = dt.datetime(2026, 1, 7, 12, 0, tzinfo=ET)  # 3営業日目の引け前
        daily = {"FFF": daily_frame(days, [100.0, 101.0, 102.0], [101.0, 100.0, 110.0])}
        flat = row(session_date="2026-01-05", ticker="FFF", lean="up", score="0.40",
                   direction="flat", horizon="3d", status="open")
        score_rows([flat], daily, {}, now_et=now)
        self.assertEqual(flat["raw_return_pct"], "")
        self.assertEqual(flat["status"], "open")

    def test_unconfirmed_same_day_bar_is_not_scored(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 5, 12, 0, tzinfo=ET)  # 引け前
        daily = {"EEE": daily_frame([day], [100.0], [110.0])}
        idx = pd.DatetimeIndex([
            dt.datetime(2026, 1, 5, 10, 0, tzinfo=ZoneInfo("America/New_York")),
        ])
        intr = pd.DataFrame(
            {"Open": [100.0], "High": [100.1], "Low": [90.0], "Close": [99.0]},
            index=idx,
        )
        bet = row(pred_id="2026-01-05-EEE-1d", session_date="2026-01-05", ticker="EEE",
                  lean="up", score="0.90", direction="up", horizon="1d", status="open",
                  target_pct="+1.2", stop_pct="-0.8")
        score_rows([bet], daily, {"EEE": intr}, now_et=now)
        self.assertEqual(bet["status"], "open")
        self.assertEqual(bet["return_pct"], "")
        self.assertEqual(bet["raw_return_pct"], "")

    def test_three_day_raw_uses_third_session_close(self):
        days = [dt.date(2026, 1, 5), dt.date(2026, 1, 6), dt.date(2026, 1, 7)]
        now = dt.datetime(2026, 1, 8, 11, 0, tzinfo=ET)
        daily = {"FFF": daily_frame(days, [100.0, 101.0, 102.0], [101.0, 100.0, 110.0])}
        bet = row(pred_id="2026-01-05-FFF-3d", session_date="2026-01-05", ticker="FFF",
                  lean="down", score="0.70", direction="down", horizon="3d", status="open",
                  target_pct="+1.2", stop_pct="-0.8")
        score_rows([bet], daily, {}, now_et=now)
        self.assertEqual(bet["raw_return_pct"], "+10.00")
        self.assertEqual(bet["return_pct"], "-10.00")

    def test_rescore_does_not_overwrite_existing_values(self):
        day = dt.date(2026, 1, 5)
        now = dt.datetime(2026, 1, 6, 11, 0, tzinfo=ET)
        daily = {"GGG": daily_frame([day], [100.0], [110.0])}
        kept = row(pred_id="2026-01-05-GGG-1d", session_date="2026-01-05", ticker="GGG",
                   lean="up", score="0.80", direction="up", horizon="1d", status="closed",
                   return_pct="-0.80", net_return_pct="-1.30", hit="FALSE",
                   raw_return_pct="+1.23", actual_open="100.00", actual_close="99.20")
        missing = row(pred_id="2026-01-05-HHH-1d", session_date="2026-01-05", ticker="HHH",
                      lean="up", score="0.50", direction="flat", horizon="1d", status="open")
        n = fill_raw_returns([kept, missing], daily, now)
        self.assertEqual(n, 0)
        self.assertEqual(kept["raw_return_pct"], "+1.23")
        self.assertEqual(kept["return_pct"], "-0.80")
        self.assertEqual(kept["actual_close"], "99.20")
        self.assertEqual(missing["raw_return_pct"], "")

    def test_write_log_roundtrip_keeps_original_columns(self):
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "docs", "predictions_log.csv")
        rows = read_log(src)
        self.assertGreater(len(rows), 4000)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "log.csv")
            write_log(rows, path)
            again = read_log(path)
        self.assertEqual(len(again), len(rows))
        self.assertEqual(list(again[0].keys()), COLS)
        for before, after in zip(rows, again):
            for col in ORIGINAL_COLS:
                self.assertEqual(after[col], before.get(col, ""))
            self.assertEqual(after["raw_return_pct"], before.get("raw_return_pct", ""))


if __name__ == "__main__":
    unittest.main()
