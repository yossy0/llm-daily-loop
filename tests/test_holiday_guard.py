"""予測ガードに NYSE 終日休場を足したことの検証。

ネットワークもログも触らない。already は確定足で絞る前の index を使う。
"""
from __future__ import annotations

import datetime as dt
import unittest

from llm_daily_loop import ET, is_nyse_session, prediction_allowed, prediction_block_reason


class _Bars:
    def __init__(self, days):
        self.index = list(days)


def _et(y, m, d, hh, mm):
    return dt.datetime(y, m, d, hh, mm, tzinfo=ET)


class PredictionAllowedTest(unittest.TestCase):
    def test_christmas_and_new_year_do_not_predict(self):
        """12/25 と 1/1 は平日・寄り前・当日足なしでも予測しない。"""
        holidays = (
            _et(2026, 12, 25, 8, 0),  # 金曜
            _et(2026, 1, 1, 8, 0),    # 木曜
        )
        for et in holidays:
            session = et.date().isoformat()
            allowed, weekday, before_open, already = prediction_allowed(et, session, {})
            self.assertTrue(weekday, session)
            self.assertTrue(before_open, session)
            self.assertFalse(already, session)
            self.assertFalse(allowed, session)

    def test_regular_weekday_before_open_predicts(self):
        """通常平日の寄り前で、当日足が無ければ予測する。"""
        et = _et(2026, 12, 23, 8, 0)  # 水曜。終日休場ではない
        session = et.date().isoformat()
        prior = _Bars([dt.date(2026, 12, 22)])
        allowed, weekday, before_open, already = prediction_allowed(
            et, session, {"AAA": prior},
        )
        self.assertTrue(weekday)
        self.assertTrue(before_open)
        self.assertFalse(already)
        self.assertTrue(allowed)

    def test_already_still_blocks_a_regular_weekday(self):
        """立会日でも、確定足で絞る前の足に当日があれば予測しない。"""
        et = _et(2026, 12, 23, 8, 0)
        session = et.date().isoformat()
        daily = {"AAA": _Bars([dt.date(2026, 12, 22), dt.date(2026, 12, 23)])}
        allowed, weekday, before_open, already = prediction_allowed(et, session, daily)
        self.assertTrue(weekday)
        self.assertTrue(before_open)
        self.assertTrue(already)
        self.assertFalse(allowed)

    def test_new_year_saturday_does_not_close_prior_friday(self):
        """2028-01-01 は土曜。振替は無く、2027-12-31 と 2032-12-31 は立会日。"""
        for day in (dt.date(2027, 12, 31), dt.date(2032, 12, 31),
                    dt.date(2026, 11, 27), dt.date(2026, 12, 24)):
            self.assertTrue(is_nyse_session(day), day)
            et = _et(day.year, day.month, day.day, 8, 0)
            allowed, weekday, before_open, already = prediction_allowed(
                et, day.isoformat(), {},
            )
            self.assertTrue(weekday, day)
            self.assertTrue(before_open, day)
            self.assertFalse(already, day)
            self.assertTrue(allowed, day)
            self.assertEqual(prediction_block_reason(et, weekday, before_open, already), "")

    def test_new_year_2027_is_closed_for_prediction_and_scoring(self):
        day = dt.date(2027, 1, 1)
        self.assertFalse(is_nyse_session(day))
        et = _et(2027, 1, 1, 8, 0)
        allowed, weekday, before_open, already = prediction_allowed(et, day.isoformat(), {})
        self.assertTrue(weekday)
        self.assertTrue(before_open)
        self.assertFalse(already)
        self.assertFalse(allowed)
        self.assertEqual(
            prediction_block_reason(et, weekday, before_open, already),
            "NYSE休場日",
        )

    def test_after_open_still_blocks_a_regular_weekday(self):
        et = _et(2026, 12, 23, 9, 30)
        session = et.date().isoformat()
        allowed, _, before_open, already = prediction_allowed(et, session, {})
        self.assertFalse(before_open)
        self.assertFalse(already)
        self.assertFalse(allowed)


if __name__ == "__main__":
    unittest.main()
