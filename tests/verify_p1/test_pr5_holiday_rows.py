"""PR5: 休場日は新規予測行を作らない。三重ガードと already の参照時点は変えない。

main() を凍結時刻とモック相場で走らせる。ネットワークは呼ばない。
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import pytest

import llm_daily_loop as loop

ET = loop.ET
WEEKDAYS = 30


def _prior_dates(session: dt.date, include_today: bool) -> list[dt.date]:
    days: list[dt.date] = []
    cursor = session - dt.timedelta(days=1)
    while len(days) < WEEKDAYS:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor -= dt.timedelta(days=1)
    days.sort()
    if include_today:
        days.append(session)
    return days


def _frame(dates: list[dt.date]) -> pd.DataFrame:
    close = [100.0 + i for i in range(len(dates))]
    open_ = [c - 0.4 for c in close]
    return pd.DataFrame(
        {"Open": open_, "High": [c + 0.2 for c in close], "Low": open_, "Close": close},
        index=list(dates),
    )


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(monkeypatch, tmp_path, when: dt.datetime, include_today: bool):
    assert when.tzinfo is not None
    # monkeypatch する前のパスが、本体が追記する本物の台帳。
    real_runs = Path(loop.RUNS)
    runs_before = _sha256(real_runs)
    fixed = when.astimezone(dt.timezone.utc)

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed.replace(tzinfo=None)
            return fixed.astimezone(tz)

    monkeypatch.setattr(loop.dt, "datetime", Frozen)
    session = when.astimezone(ET).date()
    frame = _frame(_prior_dates(session, include_today))

    def fetch_daily(tickers):
        return {t: frame.copy() for t in tickers}

    calls = []

    def predict(ctx, session_date, regime_hint="", **kwargs):
        calls.append({"session": session_date, "tickers": list(ctx)})
        return [
            {"ticker": "AAA", "lean": "up", "score": 0.80, "direction": "up",
             "catalyst_type": "earnings", "thesis": "材料"},
            {"ticker": "BBB", "lean": "down", "score": 0.70, "direction": "down",
             "catalyst_type": "guidance", "thesis": "材料"},
        ]

    log_path = tmp_path / "predictions_log.csv"
    runs_path = tmp_path / "arm_runs.csv"
    monkeypatch.setattr(loop, "fetch_daily", fetch_daily)
    monkeypatch.setattr(loop, "fetch_intraday", lambda tickers: {})
    monkeypatch.setattr(loop, "fetch_news", lambda *a, **k: [])
    monkeypatch.setattr(loop, "load_watchlist", lambda: [("AAA", "b"), ("BBB", "b")])
    monkeypatch.setattr(loop, "predict", predict)
    monkeypatch.setattr(loop, "LOG", str(log_path))
    monkeypatch.setattr(loop, "RUNS", str(runs_path))
    monkeypatch.setattr(loop.yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("yfinance を呼んだ")))

    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            loop.main()
            code = 0
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    assert _sha256(real_runs) == runs_before, "docs/arm_runs.csv がテストの実行で変わった"
    rows = []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    return {
        "rows": rows,
        "calls": calls,
        "stdout": buf.getvalue(),
        "code": code,
        "session": session.isoformat(),
        "index_has_today": session in list(frame.index),
    }


def _et(y, m, d, hh, mm):
    return dt.datetime(y, m, d, hh, mm, tzinfo=ET)


@pytest.mark.parametrize("stamp", ["2026-12-25", "2027-01-01"])
def test_full_holiday_writes_no_prediction_rows(monkeypatch, tmp_path, stamp):
    """終日休場の寄り前・当日足なしでは新規行も API 呼び出しも無い。"""
    y, m, d = (int(x) for x in stamp.split("-"))
    when = _et(y, m, d, 8, 0)
    out = _run(monkeypatch, tmp_path, when, include_today=False)
    et = when
    assert et.weekday() < 5
    assert et.time() < dt.time(9, 30)
    assert out["index_has_today"] is False
    new = [r for r in out["rows"] if r.get("session_date") == out["session"]]
    assert new == [], f"休場なのに予測行がある: {[r.get('pred_id') for r in new]}"
    assert out["calls"] == []


@pytest.mark.parametrize("stamp", ["2026-11-27", "2026-12-24", "2026-12-23"])
def test_early_close_and_normal_weekday_still_predict(monkeypatch, tmp_path, stamp):
    """早期引けと通常平日は終日休場ではない。寄り前・当日足なしなら予測する。"""
    y, m, d = (int(x) for x in stamp.split("-"))
    out = _run(monkeypatch, tmp_path, _et(y, m, d, 8, 0), include_today=False)
    new = [r for r in out["rows"] if r.get("session_date") == out["session"]]
    assert len(out["calls"]) == 1
    assert len(new) == 4  # 2銘柄 × 1d/3d
    assert {r["strategy_tag"] for r in new} == {"llm_catalyst"}
    assert {r["pred_id"] for r in new} == {
        f"{out['session']}-AAA-1d", f"{out['session']}-AAA-3d",
        f"{out['session']}-BBB-1d", f"{out['session']}-BBB-3d",
    }


def test_weekend_still_blocks(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path, _et(2026, 12, 26, 8, 0), include_today=False)
    assert out["rows"] == []
    assert out["calls"] == []


def test_at_and_after_open_still_blocks(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path, _et(2026, 12, 23, 9, 30), include_today=False)
    assert out["rows"] == []
    assert out["calls"] == []


def test_today_bar_blocks_before_confirmed_filter(monkeypatch, tmp_path):
    """already は確定足で落とす前の index を見る。08:00 の当日足は未確定だが予測しない。"""
    when = _et(2026, 12, 23, 8, 0)
    out = _run(monkeypatch, tmp_path, when, include_today=True)
    session = when.date()
    assert loop.session_bar_confirmed(session, when) is False
    assert out["index_has_today"] is True
    assert out["rows"] == []
    assert out["calls"] == []
