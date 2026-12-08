"""NYSE 公式カレンダーに対する prediction_allowed と session_bar_confirmed。

2028-01-01 と 2033-01-01 は土曜なので、前年 12/31 を振替休場にしない。
"""
from __future__ import annotations

import datetime as dt

import llm_daily_loop as loop

ET = loop.ET


def _at(y, m, d, hh=0, mm=5):
    return dt.datetime(y, m, d, hh, mm, tzinfo=ET)


def test_dec31_2027_is_a_session_when_new_year_is_saturday():
    allowed, weekday, before_open, already = loop.prediction_allowed(
        dt.datetime(2027, 12, 31, 0, 5, tzinfo=ET), "2027-12-31", {},
    )
    assert weekday and before_open and not already
    assert allowed is True
    assert loop.is_nyse_session(dt.date(2027, 12, 31)) is True
    assert loop.session_bar_confirmed(dt.date(2027, 12, 31), _at(2027, 12, 31, 16, 0)) is True


def test_dec31_2032_is_a_session_when_new_year_is_saturday():
    allowed, weekday, before_open, already = loop.prediction_allowed(
        dt.datetime(2032, 12, 31, 0, 5, tzinfo=ET), "2032-12-31", {},
    )
    assert weekday and before_open and not already
    assert allowed is True
    assert loop.is_nyse_session(dt.date(2032, 12, 31)) is True
    assert loop.session_bar_confirmed(dt.date(2032, 12, 31), _at(2032, 12, 31, 16, 0)) is True


def test_new_year_2027_friday_is_closed():
    allowed, *_ = loop.prediction_allowed(
        dt.datetime(2027, 1, 1, 0, 5, tzinfo=ET), "2027-01-01", {},
    )
    assert allowed is False
    assert loop.session_bar_confirmed(dt.date(2027, 1, 1), _at(2027, 1, 1, 16, 0)) is False


def test_session_bar_confirmed_directly_for_new_year_dates():
    """著者テスト test_new_year_2027_is_closed_for_prediction_and_scoring は
    prediction_allowed までで、採点関数を呼んでいない。ここは session_bar_confirmed だけを見る。
    """
    after_close_2027 = dt.datetime(2027, 12, 31, 16, 0, tzinfo=ET)
    after_close_2032 = dt.datetime(2032, 12, 31, 16, 0, tzinfo=ET)
    new_year_close = dt.datetime(2027, 1, 1, 16, 0, tzinfo=ET)
    next_day = dt.datetime(2027, 1, 4, 12, 0, tzinfo=ET)
    assert loop.session_bar_confirmed(dt.date(2027, 12, 31), after_close_2027) is True
    assert loop.session_bar_confirmed(dt.date(2032, 12, 31), after_close_2032) is True
    assert loop.session_bar_confirmed(dt.date(2027, 1, 1), new_year_close) is False
    assert loop.session_bar_confirmed(dt.date(2027, 1, 1), next_day) is False


def test_early_close_days_stay_open_for_prediction_and_scoring():
    for day in (dt.date(2026, 11, 27), dt.date(2026, 12, 24)):
        allowed, weekday, before_open, already = loop.prediction_allowed(
            dt.datetime(day.year, day.month, day.day, 8, 0, tzinfo=ET),
            day.isoformat(),
            {},
        )
        assert (weekday, before_open, already, allowed) == (True, True, False, True), day
        assert loop.session_bar_confirmed(day, dt.datetime(day.year, day.month, day.day, 16, 0, tzinfo=ET)) is True
