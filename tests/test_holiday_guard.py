"""予測ガードに NYSE 終日休場を足したことの検証。

ネットワークもログも触らない。already は確定足で絞る前の index を使う。
"""
from __future__ import annotations

import datetime as dt
import unittest

from llm_daily_loop import ET, prediction_allowed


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

    def test_after_open_still_blocks_a_regular_weekday(self):
        et = _et(2026, 12, 23, 9, 30)
        session = et.date().isoformat()
        allowed, _, before_open, already = prediction_allowed(et, session, {})
        self.assertFalse(before_open)
        self.assertFalse(already)
        self.assertFalse(allowed)


if __name__ == "__main__":
    unittest.main()
