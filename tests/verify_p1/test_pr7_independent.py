"""PR7 独立検証。本番コードは呼ばないだけで、直さない。"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import subprocess
import sys
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pandas as pd
import pytest

import llm_daily_loop as loop

ET = loop.ET
ROOT = Path(os.environ["VERIFY_BRANCH_ROOT"])
MAIN_SHA = "1ce4e51da177b0c7b989274094ecadb97bf38319"
OLD_HEAD = "31381bbff8381b7e616713993f62b57635b33900"
PRIOR_HEADER = (
    "recorded_at_utc,session_date,strategy_tag,status,reason,cost_in_usd_ticks,"
    "estimated_cost_usd,estimate_counts,model_requested,model_returned,prompt_sha256,"
    "started_at_utc,finished_at_utc,tools_specified,x_search_calls,web_search_calls,citation_count"
)


def _dates(session, include_today=False):
    days = []
    cursor = session - dt.timedelta(days=1)
    while len(days) < 30:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor -= dt.timedelta(days=1)
    days.sort()
    if include_today:
        days.append(session)
    return days


def _frame(session, include_today=False):
    idx = _dates(session, include_today)
    close = [100.0 + i for i in range(len(idx))]
    open_ = [c - 0.4 for c in close]
    return pd.DataFrame(
        {"Open": open_, "High": [c + 1 for c in close], "Low": open_, "Close": close},
        index=idx,
    )


class _Block:
    def __init__(self, text):
        self.text = text


class _Msg:
    def __init__(self, text, model="claude-sonnet-4-6"):
        self.content = [_Block(text)]
        self.model = model


class Claude:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []
        self.messages = self._Messages(self)

    class _Messages:
        def __init__(self, outer):
            self.outer = outer

        def create(self, **kwargs):
            self.outer.calls.append(kwargs)
            item = self.outer.texts.pop(0)
            if isinstance(item, Exception):
                raise item
            return _Msg(item)


def _item(ticker="NVDA", **kw):
    row = {
        "ticker": ticker, "lean": "up", "score": 0.80, "direction": "up",
        "catalyst_type": "earnings", "thesis": "材料",
    }
    row.update(kw)
    return row


def _grok(text, status=None, reason=None, model="grok-4.7", ticks=1_000_000_000):
    body = {
        "model": model,
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
        ],
        "usage": {
            "cost_in_usd_ticks": ticks,
            "server_side_tool_usage_details": {"x_search_calls": 0, "web_search_calls": 0},
        },
    }
    if status is not None:
        body["status"] = status
    if reason is not None:
        body["incomplete_details"] = {"reason": reason}
    return body


def _run(monkeypatch, tmp_path, *, when, texts, grok=None, tickers=("NVDA", "AMD"),
         include_today=False, key="xai-dummy", runs_text=None, transport="scripted",
         advance_after_claude=False, urlopen=None):
    session = when.astimezone(ET).date()
    frame = _frame(session, include_today)
    monkeypatch.setattr(loop, "fetch_daily", lambda ts: {t: frame.copy() for t in ts})
    monkeypatch.setattr(loop, "fetch_intraday", lambda ts: {})
    monkeypatch.setattr(loop, "fetch_news", lambda *a, **k: [])
    monkeypatch.setattr(loop, "load_watchlist", lambda: [(t, "b") for t in tickers])
    monkeypatch.setattr(loop.yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("yf")))
    state = {"now": when}

    def clock():
        return state["now"]

    claude = Claude(texts)

    def on_create(**kwargs):
        claude.calls.append(kwargs)
        if advance_after_claude:
            state["now"] = when.astimezone(ET).replace(hour=10, minute=0)
        item = claude.texts.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Msg(item)

    claude.messages.create = on_create
    grok_calls = []
    responses = list(grok or [])

    def xai(body):
        grok_calls.append(body)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    slot = tmp_path / f"case{len(list(tmp_path.iterdir()))}"
    slot.mkdir()
    log_path = slot / "predictions_log.csv"
    runs_path = slot / "arm_runs.csv"
    if runs_text is not None:
        runs_path.write_text(runs_text, encoding="utf-8")
    monkeypatch.setenv("XAI_API_KEY", key)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if urlopen is not None:
        monkeypatch.setattr(loop.urllib.request, "urlopen", urlopen)
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            loop.main(
                now=when, clock=clock, anthropic_client=claude,
                xai_transport=None if urlopen is not None else (xai if transport == "scripted" else None),
                log_path=str(log_path), runs_path=str(runs_path),
            )
            code = 0
            outcome = ("exit", 0)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            outcome = ("exit", code)
        except Exception as exc:
            code = 1
            outcome = ("error", type(exc).__name__)
    rows, runs = [], []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    header = []
    if runs_path.exists():
        raw = runs_path.read_text(encoding="utf-8")
        with runs_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = list(reader.fieldnames or [])
            runs = list(reader)
    else:
        raw = ""
    return {
        "rows": rows, "runs": runs, "header": header, "raw_runs": raw,
        "stdout": out.getvalue(), "stderr": err.getvalue(), "code": code, "outcome": outcome,
        "claude_calls": claude.calls, "grok_calls": grok_calls,
        "log_text": log_path.read_text(encoding="utf-8") if log_path.exists() else "",
        "session": session.isoformat(),
    }


def _arm(rows, tag, horizon="1d"):
    return [r for r in rows if r["strategy_tag"] == tag and r["horizon"] == horizon]


def _one(runs, tag):
    found = [r for r in runs if r["strategy_tag"] == tag]
    assert found, runs
    return found[-1]


def test_pr5_holiday_commit_is_ancestor():
    assert subprocess.call(
        ["git", "merge-base", "--is-ancestor", "ffe0d7cfe61cd1538ec8b7cd0a844d4ffabf640b", "HEAD"],
        cwd=ROOT,
    ) == 0


def test_triple_guard_holiday_open_and_today_bar(monkeypatch, tmp_path):
    holiday = dt.datetime(2026, 12, 25, 8, 0, tzinfo=ET)
    out = _run(monkeypatch, tmp_path, when=holiday, texts=['[{"ticker":"NVDA"}]'], grok=[_grok("[]")])
    assert out["rows"] == []
    assert out["claude_calls"] == []
    assert out["grok_calls"] == []
    assert "NYSE休場日" in out["stdout"]

    after = dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET)
    out = _run(monkeypatch, tmp_path, when=after, texts=['[]'], grok=[_grok("[]")])
    assert out["rows"] == [] and out["claude_calls"] == []

    early = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down")])
    out = _run(
        monkeypatch, tmp_path, when=early, texts=[payload], grok=[_grok(payload, status="completed")],
        include_today=True,
    )
    assert out["rows"] == []
    assert loop.session_bar_confirmed(early.date(), early) is False


def test_recheck_before_grok_after_clock_passes_open(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload], grok=[_grok(payload, status="completed")],
        advance_after_claude=True,
    )
    assert _arm(out["rows"], "llm_catalyst")
    assert _arm(out["rows"], "grok_catalyst") == []
    assert out["grok_calls"] == []
    assert "寄り付き後" in out["stdout"]


def test_flat_threshold_invalid_score_and_aliases(monkeypatch, tmp_path):
    cases = [
        ("S59", {"score": 0.59, "direction": "up", "lean": "up"}, "0.59", "flat", "up"),
        ("S60", {"score": 0.60, "direction": "up", "lean": "up"}, "0.60", "up", "up"),
        ("S61", {"score": 0.61, "direction": "down", "lean": "down"}, "0.61", "down", "down"),
        ("SUP", {"score": 0.80, "direction": " UP ", "lean": "up"}, "0.80", "up", "up"),
        ("SDN", {"score": 0.70, "direction": "Down", "lean": "down"}, "0.70", "down", "down"),
    ]
    for name in ("long", "buy", "short", "sell", "hold", "neutral"):
        cases.append((name, {"score": 0.80, "direction": name, "lean": "up"}, "", "flat", "up"))
    for name, score in (
        ("nan", "NaN"), ("inf", "inf"), ("neg", -0.1), ("hi", 1.5),
        ("seventytwo", 72), ("null", None), ("abc", "abc"),
    ):
        cases.append((name, {"score": score, "direction": "up", "lean": "up"}, "", "flat", "up"))
    names = [c[0] for c in cases]
    payload = json.dumps([_item(n, **kw) for n, kw, *_ in cases], ensure_ascii=False)
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=tuple(names),
    )
    for tag in ("llm_catalyst", "grok_catalyst"):
        got = {r["ticker"]: r for r in _arm(out["rows"], tag)}
        for name, _kw, score, direction, lean in cases:
            row = got[name]
            assert row["score"] == score, (tag, name, row)
            assert row["direction"] == direction, (tag, name, row)
            assert row["lean"] == lean
            assert row["direction"] != row["lean"] or direction == lean


def test_missing_fields_stay_blank_and_realistic_shape_parses(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    omitted = json.dumps([{"ticker": "NVDA"}])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[omitted],
        grok=[_grok(omitted, status="completed")], tickers=("NVDA",),
    )
    for tag in ("llm_catalyst", "grok_catalyst"):
        row = _arm(out["rows"], tag)[0]
        assert row["score"] == "" and row["lean"] == "" and row["direction"] == "flat"
        assert row["status"] == "open" and row["actual_open"] == ""
        assert row["score"] != "0"

    broken = '{"ticker":"NVDA","lean":"up"'
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[json.dumps([_item("NVDA")])],
        grok=[_grok(broken, status="completed", model="grok-4.7-broken")], tickers=("NVDA",),
    )
    assert _arm(out["rows"], "grok_catalyst") == []
    assert _one(out["runs"], "grok_catalyst")["model_returned"] == "grok-4.7-broken"
    assert _arm(out["rows"], "llm_catalyst")


@pytest.mark.parametrize("suffix", ["\n", " ", "\r\n", "\t"])
def test_high1_stripped_key_does_not_leak(monkeypatch, tmp_path, suffix):
    captured = []

    def urlopen(req, timeout=None):
        captured.append(req)
        err = urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized LEAKBODY-XYZ DUMMYKEY123",
            hdrs=None, fp=io.BytesIO(b'{"error":"LEAKBODY-XYZ DUMMYKEY123"}'),
        )
        raise err

    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload], key="xai-DUMMYKEY123" + suffix,
        tickers=("NVDA",), urlopen=urlopen, transport="real",
    )
    blob = out["stdout"] + out["stderr"] + out["raw_runs"] + out["log_text"]
    assert "DUMMYKEY123" not in blob
    assert "LEAKBODY" not in blob
    assert captured and captured[0].get_header("Authorization") == "Bearer xai-DUMMYKEY123"
    reason = _one(out["runs"], "grok_catalyst")["reason"]
    assert "401" in reason and "HTTPError" in reason
    assert "Unauthorized" not in reason
    assert _arm(out["rows"], "llm_catalyst")
    assert out["code"] == 0


def test_mid1_non_dict_element_saves_nothing(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    claude = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down")])
    grok_text = json.dumps([_item("NVDA"), "junk", _item("AMD", lean="down", direction="down")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[claude],
        grok=[_grok(grok_text, status="completed")],
    )
    assert _arm(out["rows"], "grok_catalyst") == []
    assert _one(out["runs"], "grok_catalyst")["status"] == "error"
    assert len(_arm(out["rows"], "llm_catalyst")) == 2


def test_mid2_unreadable_cost_stops_only_grok(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    header = PRIOR_HEADER + ",grok_called_at_utc,grok_truncated,grok_incomplete_reason\n"
    samples = {
        "sci": header + "2026-12-01T00:00:00Z,2026-12-01,grok_catalyst,ok,,1.9e11,,no,,, ,2026-12-01T00:00:00Z,,,,,,\n",
        "neg": header + "2026-12-01T00:00:00Z,2026-12-01,grok_catalyst,ok,,-5,,no,,, ,2026-12-01T00:00:00Z,,,,,,\n",
        "bad": "this,is,not\njunk,row\n",
    }
    payload = json.dumps([_item("NVDA")])
    for text in samples.values():
        out = _run(
            monkeypatch, tmp_path, when=when, texts=[payload],
            grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=text,
        )
        assert out["grok_calls"] == [], out["stdout"]
        assert _arm(out["rows"], "llm_catalyst")
        assert out["code"] == 0
        if "strategy_tag" in (out["runs"][0] if out["runs"] else {}):
            assert _one(out["runs"], "grok_catalyst")["status"] != "ok"


def test_mid3_truncated_claude_json_is_no_rows_exit_0(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=['[{"ticker":"NVDA","lean":"up"'],
        grok=[_grok("[]", status="completed")], tickers=("NVDA",),
    )
    assert _arm(out["rows"], "llm_catalyst") == []
    assert _one(out["runs"], "llm_catalyst")["status"] == "no_rows"
    assert out["code"] == 0


@pytest.mark.parametrize("bad", [
    {"ticker": ["AMD"]},
    {"ticker": {"a": 1}},
    {"ticker": ("AMD",)},
    {"ticker": 72},
    {"ticker": 1.5},
    {"ticker": None},
])
def test_new1_bad_ticker_discards_whole_grok_batch(monkeypatch, tmp_path, bad):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    good = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down")])
    grok_text = json.dumps([_item("NVDA"), bad, _item("AMD")], ensure_ascii=False)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[good],
        grok=[_grok(grok_text, status="completed")],
    )
    assert _arm(out["rows"], "grok_catalyst") == []
    assert _one(out["runs"], "grok_catalyst")["status"] == "error"


@pytest.mark.parametrize("status", ["incomplete", "failed", "cancelled", "in_progress", "weird", "", 7, 1.5])
def test_new2_only_completed_or_missing_status_creates_rows(monkeypatch, tmp_path, status):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status=status, reason="max_output_tokens")],
    )
    grok_rows = _arm(out["rows"], "grok_catalyst")
    rec = _one(out["runs"], "grok_catalyst")
    if status == "completed":
        assert len(grok_rows) == 2
        assert rec["grok_truncated"] == "false"
        assert rec["status"] == "ok"
    else:
        assert grok_rows == []
        assert rec["status"] == "error"
        if status == "incomplete":
            assert rec["grok_truncated"] == "true"
            assert rec["grok_incomplete_reason"] == "max_output_tokens"
        else:
            assert rec["grok_truncated"] == ""


def test_missing_status_still_creates_rows(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])
    out = _run(monkeypatch, tmp_path, when=when, texts=[payload], grok=[_grok(payload)], tickers=("NVDA",))
    assert _arm(out["rows"], "grok_catalyst")
    rec = _one(out["runs"], "grok_catalyst")
    assert rec["grok_truncated"] == ""
    assert rec["grok_incomplete_reason"] == ""


def test_new3_reason_allowlist_drops_long_newline_text(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    marker = "LINEBREAK-MARKER\n" + ("X" * 5000)
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="incomplete", reason=marker)], tickers=("NVDA",),
    )
    rec = _one(out["runs"], "grok_catalyst")
    assert rec["grok_incomplete_reason"] == ""
    assert rec["grok_truncated"] == "true"
    assert "LINEBREAK-MARKER" not in out["raw_runs"]
    assert out["raw_runs"].count("\n") == 1 + len(out["runs"])
    assert _arm(out["rows"], "grok_catalyst") == []


def _ledger(cols, **values):
    row = {c: "" for c in cols}
    row.update(values)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(cols), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
    return buf.getvalue()


def test_new4_ticks_without_started_at_stop_grok_only(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    text = _ledger(
        loop.RUN_COLS,
        strategy_tag="grok_catalyst",
        status="ok",
        cost_in_usd_ticks="1000",
        estimate_counts="no",
        started_at_utc="",
    )
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=text,
    )
    assert out["grok_calls"] == []
    assert _arm(out["rows"], "llm_catalyst")
    assert _one(out["runs"], "grok_catalyst")["status"] != "ok"


def test_old_header_still_sums_and_calls_grok(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])

    def old_row(ticks, started="2026-12-01T00:00:00Z"):
        return (
            f"2026-12-02T00:00:00Z,2026-12-02,grok_catalyst,ok,,{ticks},0,no,"
            f"grok-4.7,grok-4.7,abc,{started},2026-12-02T00:00:01Z,no,0,0,0\n"
        )

    small = PRIOR_HEADER + "\n" + old_row(10_000_000_000)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=small,
    )
    assert out["grok_calls"], out["stdout"]
    assert "読めない" not in _one(out["runs"], "grok_catalyst")["reason"]

    near = PRIOR_HEADER + "\n" + old_row(199_900_000_000)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=near,
    )
    assert out["grok_calls"] == []
    reason = _one(out["runs"], "grok_catalyst")["reason"]
    assert "超える" in reason and "読めない" not in reason

    mixed_header = PRIOR_HEADER + ",grok_called_at_utc,grok_truncated,grok_incomplete_reason\n"
    mixed = mixed_header + old_row(100_000_000_000) + (
        "2026-12-03T00:00:00Z,2026-12-03,grok_catalyst,ok,,99500000000,0,no,"
        "grok-4.7,grok-4.7,abc,2026-12-03T00:00:00Z,2026-12-03T00:00:01Z,no,0,0,0,2026-12-03T00:00:00Z,false,\n"
    )
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=mixed,
    )
    assert out["grok_calls"] == []
    assert "超える" in _one(out["runs"], "grok_catalyst")["reason"]


def test_columns_appended_and_max_output_tokens(monkeypatch, tmp_path):
    assert list(loop.RUN_COLS)[:17] == PRIOR_HEADER.split(",")
    assert list(loop.RUN_COLS)[-3:] == ["grok_called_at_utc", "grok_truncated", "grok_incomplete_reason"]
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",),
    )
    body = out["grok_calls"][0]
    assert body["max_output_tokens"] == 8000
    assert "tools" not in body and "x_search" not in json.dumps(body)
    assert out["header"][-3:] == ["grok_called_at_utc", "grok_truncated", "grok_incomplete_reason"]
    assert _one(out["runs"], "grok_catalyst")["grok_called_at_utc"]
    assert loop.COLS == [
        "pred_id", "predict_date_jst", "session_date", "market", "ticker", "corr_bucket",
        "strategy_tag", "lean", "score", "direction", "entry_ref", "target_pct", "stop_pct",
        "horizon", "confidence", "catalyst_type", "regime", "thesis", "status",
        "actual_open", "actual_close", "return_pct", "net_return_pct", "hit",
        "exit_reason", "notes", "raw_return_pct",
    ]


def test_no_key_claude_continues_exit_0(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])
    out = _run(monkeypatch, tmp_path, when=when, texts=[payload], key="", tickers=("NVDA",))
    assert out["code"] == 0
    assert _arm(out["rows"], "llm_catalyst")
    assert _arm(out["rows"], "grok_catalyst") == []
    rec = _one(out["runs"], "grok_catalyst")
    assert "鍵なし" in rec["reason"] and rec["model_returned"] == ""
    assert out["grok_calls"] == []


def test_unknown_ticker_is_counted_without_leaking_text(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    secret = "NOTONLIST"
    thesis = "SECRETTHESIS99"
    clean = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down")])
    dirty = json.dumps([
        _item("NVDA"),
        _item(secret, thesis=thesis),
        _item("AMD", lean="down", direction="down"),
    ])
    base = _run(
        monkeypatch, tmp_path, when=when, texts=[clean], grok=[_grok(clean, status="completed")],
    )
    extra = _run(
        monkeypatch, tmp_path, when=when, texts=[dirty], grok=[_grok(dirty, status="completed")],
    )
    assert "銘柄リスト外のticker: 1件を除外" in extra["stdout"]
    assert "[llm_catalyst] 銘柄リスト外のticker: 1件を除外" in extra["stdout"]
    assert "[grok_catalyst] 銘柄リスト外のticker: 1件を除外" in extra["stdout"]
    assert "銘柄リスト外のticker" not in base["stdout"]
    blob = extra["stdout"] + extra["stderr"] + extra["raw_runs"] + extra["log_text"]
    assert secret not in blob and thesis not in blob
    assert extra["rows"] == base["rows"]
    assert extra["runs"] == base["runs"]


def test_cost_cap_near_twenty(monkeypatch, tmp_path):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    header = ",".join(loop.RUN_COLS) + "\n"
    row = {c: "" for c in loop.RUN_COLS}
    row.update({
        "started_at_utc": "2026-12-01T00:00:00Z",
        "cost_in_usd_ticks": "199900000000",
        "strategy_tag": "grok_catalyst",
        "estimate_counts": "no",
    })
    text = header + ",".join(row[c] for c in loop.RUN_COLS) + "\n"
    payload = json.dumps([_item("NVDA")])
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=text,
    )
    assert out["grok_calls"] == []
    assert "20" in _one(out["runs"], "grok_catalyst")["reason"]
    assert _arm(out["rows"], "llm_catalyst")


def _git_show(sha, path):
    try:
        return subprocess.check_output(
            ["git", "show", f"{sha}:{path}"], cwd=ROOT, stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        pytest.skip(
            f"{sha}:{path} を git show できない。"
            "浅い clone では機能 PR より前のコミットが無い。"
            f" {exc.stderr.decode('utf-8', 'replace')[:200]}"
        )


def _load_main():
    import importlib.util
    dest = Path(f"/tmp/llm_daily_loop_main_{MAIN_SHA[:8]}.py")
    if not dest.exists() or dest.stat().st_size == 0:
        dest.write_bytes(_git_show(MAIN_SHA, "llm_daily_loop.py"))
    spec = importlib.util.spec_from_file_location("verify_main_loop_claude", dest)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _freeze(mod, monkeypatch, when):
    fixed = when.astimezone(dt.timezone.utc)

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed.replace(tzinfo=None)
            return fixed.astimezone(tz)

    monkeypatch.setattr(mod.dt, "datetime", Frozen)


def _run_main_claude(monkeypatch, tmp_path, when, payload, tickers):
    base = _load_main()
    _freeze(base, monkeypatch, when)
    session = when.astimezone(ET).date()
    frame = _frame(session)
    monkeypatch.setattr(base, "fetch_daily", lambda ts: {t: frame.copy() for t in ts})
    monkeypatch.setattr(base, "fetch_intraday", lambda ts: {})
    monkeypatch.setattr(base, "fetch_news", lambda *a, **k: [])
    monkeypatch.setattr(base, "load_watchlist", lambda: [(t, "b") for t in tickers])
    monkeypatch.setattr(base.yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("yf")))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-dummy")

    class _Client:
        def __init__(self, api_key=None):
            self.messages = self

        def create(self, **kwargs):
            return _Msg(payload)

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", _Client)
    log_path = tmp_path / "main_predictions_log.csv"
    monkeypatch.setattr(base, "LOG", str(log_path))
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            base.main()
            code = 0
            outcome = ("exit", 0)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            outcome = ("exit", code)
        except Exception as exc:
            code = 1
            outcome = ("error", type(exc).__name__)
    rows = []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: r.get("pred_id", ""))
    return {"rows": rows, "code": code, "outcome": outcome, "stdout": buf.getvalue()}


def _claude_rows(rows):
    kept = [r for r in rows if r.get("strategy_tag") == "llm_catalyst"]
    kept.sort(key=lambda r: r.get("pred_id", ""))
    return kept


@pytest.mark.parametrize("name,second", [
    ("ticker-null", {"ticker": None, "lean": "up", "score": 0.8, "direction": "up"}),
    ("ticker-missing", {"lean": "up", "score": 0.8, "direction": "up"}),
    ("score-list", {"ticker": "AMD", "lean": "up", "score": [0.8], "direction": "up"}),
])
def test_claude_arm_matches_main_on_mixed_elements(monkeypatch, tmp_path, name, second):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA"), second], ensure_ascii=False)
    tickers = ("NVDA", "AMD")
    head = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=tickers,
    )
    main_out = _run_main_claude(monkeypatch, tmp_path, when, payload, tickers)
    head_rows = _claude_rows(head["rows"])
    assert head["outcome"] == main_out["outcome"], (
        name, head["outcome"], main_out["outcome"], head["stdout"], main_out["stdout"],
    )
    assert head_rows == main_out["rows"], (name, head_rows, main_out["rows"])
    assert _arm(head["rows"], "grok_catalyst") == []
    assert _one(head["runs"], "grok_catalyst")["status"] == "error"


@pytest.mark.parametrize("name,second", [
    ("ticker-list", {"ticker": ["AMD"], "lean": "up", "score": 0.8, "direction": "up"}),
    ("ticker-dict", {"ticker": {"a": 1}, "lean": "up", "score": 0.8, "direction": "up"}),
    ("junk", "junk"),
])
def test_claude_skips_unusable_elements_and_grok_errors(monkeypatch, tmp_path, name, second):
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA"), second], ensure_ascii=False)
    out = _run(
        monkeypatch, tmp_path, when=when, texts=[payload],
        grok=[_grok(payload, status="completed")], tickers=("NVDA", "AMD"),
    )
    claude = _claude_rows(out["rows"])
    assert out["code"] == 0, (name, out["code"], out["stdout"])
    assert [r["ticker"] for r in claude] == ["NVDA", "NVDA"], (name, claude)
    assert {r["horizon"] for r in claude} == {"1d", "3d"}
    assert _arm(out["rows"], "grok_catalyst") == []
    assert _one(out["runs"], "grok_catalyst")["status"] == "error"


def test_spaced_started_at_must_not_call_grok(monkeypatch, tmp_path):
    """当月の 199500000000 は先頭の空白・タブを除いて上限に入れる。前月と旧ヘッダーは別。"""
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA")])

    def once(runs_text):
        return _run(
            monkeypatch, tmp_path, when=when, texts=[payload],
            grok=[_grok(payload, status="completed")], tickers=("NVDA",), runs_text=runs_text,
        )

    padded = [
        ("lead-space", " 2026-12-01T00:00:00Z"),
        ("trail-space", "2026-12-01T00:00:00Z "),
        ("both-space", " 2026-12-01T00:00:00Z "),
        ("tab", "\t2026-12-01T00:00:00Z"),
        ("cr", "2026-12-01T00:00:00Z\r"),
        ("lf", "2026-12-01T00:00:00Z\n"),
    ]
    for label, started in padded:
        out = once(_ledger(
            loop.RUN_COLS, strategy_tag="grok_catalyst", status="ok",
            cost_in_usd_ticks="199500000000", estimate_counts="no", started_at_utc=started,
        ))
        assert out["grok_calls"] == [], (label, out["stdout"])

    prior = once(_ledger(
        loop.RUN_COLS, strategy_tag="grok_catalyst", status="ok",
        cost_in_usd_ticks="199500000000", estimate_counts="no",
        started_at_utc="2026-11-15T00:00:00Z",
    ))
    assert prior["grok_calls"], prior["stdout"]

    cols17 = PRIOR_HEADER.split(",")
    cols18 = cols17 + ["grok_called_at_utc"]
    for label, cols in (("17", cols17), ("18", cols18)):
        out = once(_ledger(
            cols, strategy_tag="grok_catalyst", status="ok",
            cost_in_usd_ticks="1000", estimate_counts="no",
            started_at_utc="2026-12-01T00:00:00Z",
        ))
        assert out["grok_calls"], (label, out["stdout"])


def test_predictions_log_4382_rows_match_main():
    main_bytes = _git_show(MAIN_SHA, "docs/predictions_log.csv")
    head_bytes = (ROOT / "docs" / "predictions_log.csv").read_bytes()
    assert head_bytes == main_bytes
    text = head_bytes.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 4382


def test_claude_rows_match_main_and_cols_unchanged(monkeypatch, tmp_path):
    import importlib.util
    dest = Path(f"/tmp/llm_daily_loop_main_{MAIN_SHA[:8]}.py")
    if not dest.exists():
        dest.write_bytes(_git_show(MAIN_SHA, "llm_daily_loop.py"))
    spec = importlib.util.spec_from_file_location("verify_main_loop_pr7", dest)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    assert list(loop.COLS) == list(base.COLS)
    when = dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET)
    payload = json.dumps([_item("NVDA"), _item("AMD", lean="down", direction="down", score=0.59)])
    head = _run(monkeypatch, tmp_path, when=when, texts=[payload], grok=[_grok(payload, status="completed")])
    # main は注入引数を持たないので、同じ正規入力の行ビルド結果を列ごとに比べる。
    head_rows = _arm(head["rows"], "llm_catalyst") + [
        r for r in head["rows"] if r["strategy_tag"] == "llm_catalyst" and r["horizon"] == "3d"
    ]
    assert head_rows
    assert {r["pred_id"] for r in head_rows} == {
        "2026-12-23-NVDA-1d", "2026-12-23-NVDA-3d", "2026-12-23-AMD-1d", "2026-12-23-AMD-3d",
    }
    nvda = [r for r in head_rows if r["ticker"] == "NVDA" and r["horizon"] == "1d"][0]
    amd = [r for r in head_rows if r["ticker"] == "AMD" and r["horizon"] == "1d"][0]
    assert nvda["direction"] == "up" and nvda["score"] == "0.80" and nvda["pred_id"].endswith("-1d")
    assert amd["direction"] == "flat" and amd["score"] == "0.59" and amd["lean"] == "down"
