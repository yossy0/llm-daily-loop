"""Grok アームの並走。ネットワークも本物の鍵も使わない。"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import llm_daily_loop as m


def _legacy(p):
    """main 331e7a4 の新規行パース。正規入力がこれと一致することを見る。"""
    lean_raw = str(p.get("lean") or "").strip().lower()
    lean = lean_raw if lean_raw in ("up", "down") else ""
    score_val = m.parse_score(p.get("score"))
    direction = p.get("direction", "flat")
    if score_val is None:
        if direction in ("up", "down"):
            direction = "flat"
    elif direction in ("up", "down") and score_val < m.SCORE_THRESHOLD:
        direction = "flat"
    if score_val is None:
        score_s, conf = "", 1
    else:
        score_s = f"{score_val:.2f}"
        conf = 3 if score_val >= 0.75 else (2 if score_val >= m.SCORE_THRESHOLD else 1)
    return lean, score_s, direction, conf


class NormalizeTest(unittest.TestCase):
    def test_canonical_inputs_match_the_previous_parser(self):
        cases = [
            {"lean": "up", "score": 0.72, "direction": "up"},
            {"lean": "up", "score": 0.50, "direction": "up"},
            {"lean": "down", "score": 0.60, "direction": "down"},
            {"lean": "down", "score": 0.80, "direction": "down"},
            {"lean": "UP", "score": "0.72", "direction": "up"},
            {"lean": "sideways", "score": 0.90, "direction": "up"},
            {"lean": "up", "score": 0.70},
            {"lean": "up", "direction": "up"},
            {"lean": "up", "score": "", "direction": "down"},
            {"lean": "up", "score": 0, "direction": "up"},
            {"lean": "up", "score": 1, "direction": "down"},
        ]
        for p in cases:
            got = m.normalize_new_prediction(p)
            lean, score, direction, conf = _legacy(p)
            self.assertEqual(
                (got["lean"], got["score"], got["direction"], got["confidence"]),
                (lean, score, direction, conf),
                p,
            )

    def test_out_of_range_score_and_bad_direction_become_blank_flat(self):
        for p in (
            {"lean": "up", "score": 72, "direction": "up"},
            {"lean": "up", "score": float("nan"), "direction": "up"},
            {"lean": "up", "score": float("inf"), "direction": "down"},
            {"lean": "down", "score": -0.01, "direction": "down"},
            {"lean": "up", "score": 0.72, "direction": "nope"},
            {"lean": "up", "score": 0.72, "direction": None},
        ):
            got = m.normalize_new_prediction(p)
            self.assertEqual(got["score"], "", p)
            self.assertEqual(got["direction"], "flat", p)
            self.assertEqual(got["confidence"], 1, p)

    def test_direction_normalization_is_only_case_and_whitespace(self):
        up = m.normalize_new_prediction(
            {"lean": "up", "score": 0.72, "direction": "  UP  "})
        self.assertEqual(up["direction"], "up")
        self.assertEqual(up["score"], "0.72")
        flat = m.normalize_new_prediction(
            {"lean": "down", "score": 0.80, "direction": "Flat"})
        self.assertEqual(flat["direction"], "flat")
        self.assertEqual(flat["score"], "0.80")
        for alias in ("long", " long ", "short", "buy", "sell", "hold", "bullish"):
            got = m.normalize_new_prediction(
                {"lean": "up", "score": 0.80, "direction": alias})
            self.assertEqual(got["direction"], "flat", alias)
            self.assertEqual(got["score"], "", alias)


class _Client:
    def __init__(self, payload, fail=False):
        self.payload = payload
        self.fail = fail
        self.calls = 0
        self.kwargs = None
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("claude down")
        self.kwargs = kwargs
        content = type("C", (), {"text": json.dumps(self.payload)})()
        return type("M", (), {"content": [content], "model": "claude-sonnet-4-6"})()


class ArmRunTest(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for name in ("fetch_daily", "fetch_intraday", "build_context"):
            self._saved[name] = getattr(m, name)
        m.fetch_daily = lambda tickers: {}
        m.fetch_intraday = lambda tickers: {}
        ticker, bucket = m.load_watchlist()[0]
        self.ticker, self.bucket = ticker, bucket

        def ctx(pairs, daily):
            return {ticker: {
                "bucket": bucket, "chg_1d": 1.0, "chg_5d": -2.0,
                "chg_20d": 3.5, "last_close": 100.0, "news": ["headline"],
            }}

        m.build_context = ctx
        self._anthropic = os.environ.pop("ANTHROPIC_API_KEY", None)
        self._xai = os.environ.pop("XAI_API_KEY", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "log.csv")
        self.runs = os.path.join(self.tmp.name, "runs.csv")
        self.now = dt.datetime(2026, 12, 23, 8, 0, tzinfo=m.ET)

    def tearDown(self):
        for name, fn in self._saved.items():
            setattr(m, name, fn)
        if self._anthropic is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = self._anthropic
        if self._xai is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = self._xai
        self.tmp.cleanup()

    def pred(self, **kw):
        base = {
            "ticker": self.ticker, "lean": "up", "score": 0.72, "direction": "up",
            "catalyst_type": "earnings", "thesis": "材料",
        }
        base.update(kw)
        return base

    def drive(self, client, transport=None, now=None, clock=None):
        moment = now or self.now
        buf = io.StringIO()
        code = None
        with redirect_stdout(buf):
            try:
                m.main(
                    now=moment,
                    clock=clock or (lambda: moment),
                    anthropic_client=client,
                    xai_transport=transport,
                    log_path=self.log,
                    runs_path=self.runs,
                )
            except SystemExit as e:
                code = e.code
        try:
            runs = m.read_runs(self.runs)
        except m.CostLedgerError:
            runs = []
        return code, buf.getvalue(), m.read_log(self.log), runs

    def test_prompt_text_is_shared_and_tools_are_absent(self):
        ctx = m.build_context([], {})
        user = m.build_prediction_user_prompt(ctx, "2026-12-23")
        line = (f"{self.ticker} [{self.bucket}] 終値100.0 "
                "1d+1.0% 5d-2.0% 20d+3.5% :: headline")
        self.assertIn(line, user)
        self.assertTrue(user.startswith("対象セッション: 2026-12-23（米国市場・寄り付き前）\n"))
        empty = dict(ctx)
        empty[self.ticker] = dict(ctx[self.ticker], news=[])
        self.assertIn("(ニュース無し)", m.build_prediction_user_prompt(empty, "2026-12-23"))
        claude = m.claude_request_kwargs(user)
        grok = m.grok_request_body(user)
        self.assertEqual(claude["messages"][0]["content"], user)
        self.assertEqual(claude["system"], m.SYSTEM)
        self.assertEqual(grok["input"][0]["content"], m.SYSTEM)
        self.assertEqual(grok["input"][1]["content"], user)
        self.assertEqual(grok["model"], "grok-4.7")
        self.assertEqual(grok["max_output_tokens"], 8000)
        self.assertEqual(grok["reasoning"], {"effort": "medium"})
        self.assertNotIn("tools", grok)
        self.assertNotIn("search_parameters", grok)
        self.assertNotIn("x_search", json.dumps(grok))
        self.assertEqual(m.prompt_sha256(user), m.prompt_sha256(user))

    def test_missing_key_keeps_claude_and_records_why(self):
        client = _Client([self.pred()])
        def transport(_body):
            raise AssertionError("Grok API を呼んではいけない")
        code, out, rows, runs = self.drive(client, transport)
        self.assertIsNone(code)
        self.assertEqual(client.calls, 1)
        self.assertEqual([r["strategy_tag"] for r in rows], ["llm_catalyst", "llm_catalyst"])
        self.assertEqual(rows[0]["pred_id"], f"2026-12-23-{self.ticker}-1d")
        self.assertEqual(rows[0]["direction"], "up")
        self.assertEqual(rows[0]["score"], "0.72")
        self.assertEqual(rows[1]["direction"], "flat")
        self.assertEqual(rows[1]["horizon"], "3d")
        self.assertEqual(rows[0]["notes"], f"model={m.MODEL}")
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"]
        self.assertEqual(len(grok), 1)
        self.assertEqual(grok[0]["status"], "skipped")
        self.assertEqual(grok[0]["reason"], "鍵なし")
        self.assertEqual(grok[0]["grok_called_at_utc"], "")
        self.assertIn("鍵なし", out)
        claude = [r for r in runs if r["strategy_tag"] == "llm_catalyst"][0]
        self.assertEqual(claude["prompt_sha256"], grok[0]["prompt_sha256"])
        self.assertNotEqual(claude["prompt_sha256"], "")

    def test_both_arms_share_the_request_and_grok_id_is_distinct(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        bodies = []

        def transport(body):
            bodies.append(body)
            return {
                "model": "grok-4.7-returned",
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps([self.pred()])}],
                }],
                "usage": {
                    "cost_in_usd_ticks": 158500,
                    "server_side_tool_usage_details": {
                        "x_search_calls": 0, "web_search_calls": 0,
                    },
                },
                "citations": ["https://example.com/a"],
            }

        client = _Client([self.pred()])
        code, _out, rows, runs = self.drive(client, transport)
        self.assertIsNone(code)
        self.assertEqual(len(bodies), 1)
        self.assertEqual(
            client.kwargs["messages"][0]["content"],
            bodies[0]["input"][1]["content"],
        )
        self.assertNotIn("tools", bodies[0])
        by_tag = {}
        for r in rows:
            by_tag.setdefault(r["strategy_tag"], []).append(r)
        self.assertEqual(len(by_tag["llm_catalyst"]), 2)
        self.assertEqual(len(by_tag["grok_catalyst"]), 2)
        g = by_tag["grok_catalyst"][0]
        c = by_tag["llm_catalyst"][0]
        self.assertEqual(g["pred_id"], f"2026-12-23-{self.ticker}-1d-grok_catalyst")
        self.assertEqual(c["pred_id"], f"2026-12-23-{self.ticker}-1d")
        for field in ("lean", "score", "direction", "thesis", "catalyst_type", "horizon"):
            self.assertEqual(g[field], c[field], field)
        self.assertEqual(g["notes"], "model=grok-4.7")
        grok_run = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok_run["status"], "ok")
        self.assertTrue(grok_run["grok_called_at_utc"])
        self.assertEqual(grok_run["grok_called_at_utc"], grok_run["started_at_utc"])
        self.assertEqual(grok_run["cost_in_usd_ticks"], "158500")
        self.assertEqual(grok_run["model_returned"], "grok-4.7-returned")
        claude_run = [r for r in runs if r["strategy_tag"] == "llm_catalyst"][0]
        self.assertEqual(claude_run["model_returned"], "claude-sonnet-4-6")
        self.assertEqual(grok_run["grok_truncated"], "")
        self.assertEqual(grok_run["grok_incomplete_reason"], "")
        self.assertEqual(claude_run["grok_truncated"], "")
        self.assertEqual(claude_run["grok_incomplete_reason"], "")
        self.assertEqual(grok_run["tools_specified"], "no")
        self.assertEqual(grok_run["x_search_calls"], "0")
        self.assertEqual(grok_run["web_search_calls"], "0")
        self.assertEqual(grok_run["citation_count"], "1")
        self.assertEqual(grok_run["estimate_counts"], "no")
        self.assertNotIn("unit-test-key", json.dumps(runs))

    def test_second_run_calls_neither_api(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        client = _Client([self.pred()])
        calls = {"n": 0}

        def transport(_body):
            calls["n"] += 1
            return {
                "model": "grok-4.7",
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps([self.pred()])}],
                }],
                "usage": {"cost_in_usd_ticks": 10},
            }

        self.drive(client, transport)
        self.assertEqual(client.calls, 1)
        self.assertEqual(calls["n"], 1)

        def boom(_body):
            raise AssertionError("Grok を再呼び出しした")

        again = _Client([self.pred()], fail=True)
        code, _out, rows, runs = self.drive(again, boom)
        self.assertIsNone(code)
        self.assertEqual(again.calls, 0)
        self.assertEqual(len(rows), 4)
        reasons = [r["reason"] for r in runs if r["status"] == "skipped"]
        self.assertTrue(any("llm_catalyst 行が既にある" in r for r in reasons))
        self.assertTrue(any("grok_catalyst 行が既にある" in r for r in reasons))

    def test_rerun_does_not_call_only_grok(self):
        self.drive(_Client([self.pred()]), lambda _body: (_ for _ in ()).throw(
            AssertionError("鍵なしなのに Grok を呼んだ")))
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def boom(_body):
            raise AssertionError("Grok だけを再呼び出しした")

        code, _out, rows, runs = self.drive(_Client([self.pred()], fail=True), boom)
        self.assertIsNone(code)
        self.assertFalse(any(r["strategy_tag"] == "grok_catalyst" for r in rows))
        self.assertTrue(any("Grok だけを再呼び出ししない" in r["reason"] for r in runs))

    def test_recheck_after_the_open_does_not_call_grok(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        later = dt.datetime(2026, 12, 23, 9, 30, tzinfo=m.ET)

        def transport(_body):
            raise AssertionError("寄り後に Grok を呼んだ")

        code, _out, rows, runs = self.drive(_Client([self.pred()]), transport, clock=lambda: later)
        self.assertIsNone(code)
        self.assertEqual([r["strategy_tag"] for r in rows], ["llm_catalyst", "llm_catalyst"])
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["reason"], "寄り付き後（呼び出し直前の再判定）")

    def test_monthly_cap_skips_before_the_call(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        spent = {
            "started_at_utc": "2026-12-01T00:00:00Z",
            "cost_in_usd_ticks": str(int(20 * m.TICKS_PER_USD)),
            "estimate_counts": "no",
        }
        m.append_runs([spent], self.runs)

        def transport(_body):
            raise AssertionError("上限超えで Grok を呼んだ")

        code, _out, rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertEqual(len(rows), 2)
        grok = [r for r in runs if r["strategy_tag"] == m.GROK_STRATEGY and r["status"] == "skipped"]
        self.assertTrue(grok)
        self.assertIn("20 USD を超える", grok[-1]["reason"])
        self.assertNotEqual(grok[-1]["estimated_cost_usd"], "")

    def test_timeout_records_estimate_and_does_not_fail_the_job(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            raise TimeoutError("timed out")

        code, out, rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertEqual(len(rows), 2)
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "error")
        self.assertEqual(grok["reason"], "時間切れ")
        self.assertEqual(grok["cost_in_usd_ticks"], "")
        self.assertEqual(grok["estimate_counts"], "yes")
        self.assertIn("時間切れ", out)

    def test_secret_is_not_written_when_the_transport_fails(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            raise RuntimeError("boom unit-test-key")

        _code, out, _rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertNotIn("unit-test-key", out)
        self.assertNotIn("unit-test-key", json.dumps(runs))
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["reason"], "RuntimeError")

    def test_bad_json_creates_no_grok_rows(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            return {
                "model": "grok-4.7-returned",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": "not-json"},
                ]}],
                "usage": {"cost_in_usd_ticks": 99},
            }

        code, _out, rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertTrue(all(r["strategy_tag"] == "llm_catalyst" for r in rows))
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "error")
        self.assertIn("JSON", grok["reason"])
        self.assertEqual(grok["cost_in_usd_ticks"], "99")
        self.assertEqual(grok["model_returned"], "grok-4.7-returned")
        self.assertEqual(grok["x_search_calls"], "")
        self.assertEqual(grok["citation_count"], "")

    def test_bad_score_is_blank_for_both_arms(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        payload = [self.pred(direction="UP", score=72)]

        def transport(_body):
            return {
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps(payload)},
                ]}],
                "usage": {"cost_in_usd_ticks": 1},
            }

        _code, _out, rows, _runs = self.drive(_Client(payload), transport)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["score"] == "" and r["direction"] == "flat" for r in rows))
        self.assertEqual(
            {r["strategy_tag"] for r in rows},
            {"llm_catalyst", "grok_catalyst"},
        )

    def test_claude_failure_still_exits_nonzero_after_grok(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            return {
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps([self.pred()])},
                ]}],
                "usage": {"cost_in_usd_ticks": 5},
            }

        code, _out, rows, _runs = self.drive(_Client([self.pred()], fail=True), transport)
        self.assertEqual(code, 1)
        self.assertTrue(all(r["strategy_tag"] == "grok_catalyst" for r in rows))
        self.assertEqual(len(rows), 2)

    def test_holiday_calls_neither_api(self):
        client = _Client([self.pred()])

        def transport(_body):
            raise AssertionError("休場日に Grok を呼んだ")

        holiday = dt.datetime(2026, 12, 25, 8, 0, tzinfo=m.ET)
        code, _out, rows, runs = self.drive(client, transport, now=holiday)
        self.assertIsNone(code)
        self.assertEqual(client.calls, 0)
        self.assertEqual(rows, [])
        self.assertTrue(any(
            r["strategy_tag"] == "llm_catalyst" and r["reason"] == "NYSE休場" for r in runs
        ))
        self.assertTrue(any(
            r["strategy_tag"] == "grok_catalyst" and r["reason"] == "NYSE休場" for r in runs
        ))

    def test_existing_row_is_not_rewritten(self):
        old = {c: "" for c in m.COLS}
        old.update({
            "pred_id": "old-id", "session_date": "2026-01-05", "ticker": "AAA",
            "strategy_tag": "llm_catalyst", "horizon": "1d", "thesis": "keep-me",
            "status": "closed", "score": "0.80", "lean": "up", "direction": "up",
            "notes": "model=claude-sonnet-4-6", "raw_return_pct": "+1.00",
        })
        m.write_log([old], self.log)
        self.drive(_Client([self.pred()]))
        kept = [r for r in m.read_log(self.log) if r["pred_id"] == "old-id"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["thesis"], "keep-me")
        self.assertEqual(kept[0]["raw_return_pct"], "+1.00")
        self.assertEqual(kept[0]["score"], "0.80")
        self.assertEqual(kept[0]["strategy_tag"], "llm_catalyst")

    def test_newline_in_key_is_not_logged(self):
        secret = "xai-DUMMYKEY123"
        os.environ["XAI_API_KEY"] = "  " + secret + "\n"
        old_url, old_timeout = m.XAI_RESPONSES_URL, m.GROK_HTTP_TIMEOUT_SEC
        m.XAI_RESPONSES_URL = "http://127.0.0.1:9/v1/responses"
        m.GROK_HTTP_TIMEOUT_SEC = 2
        try:
            code, out, rows, runs = self.drive(_Client([self.pred()]))
        finally:
            m.XAI_RESPONSES_URL = old_url
            m.GROK_HTTP_TIMEOUT_SEC = old_timeout
        self.assertIsNone(code)
        self.assertEqual([r["strategy_tag"] for r in rows], ["llm_catalyst", "llm_catalyst"])
        blob = out + json.dumps(runs, ensure_ascii=False)
        self.assertNotIn(secret, blob)
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "error")
        self.assertNotIn(":", grok["reason"])
        self.assertTrue(grok["grok_called_at_utc"])

    def test_invalid_prediction_element_writes_no_grok_rows(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        payload = [self.pred(), "junk", self.pred()]

        def transport(_body):
            return {
                "model": "grok-4.7",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps(payload)},
                ]}],
                "usage": {"cost_in_usd_ticks": 3},
            }

        code, _out, rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertEqual([r["strategy_tag"] for r in rows], ["llm_catalyst", "llm_catalyst"])
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "error")
        self.assertEqual(grok["reason"], "TypeError")

    def test_unreadable_ledger_stops_only_grok(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        with open(self.runs, "w", encoding="utf-8") as f:
            f.write("started_at_utc,cost_in_usd_ticks\n2026-12-01T00:00:00Z,1.9e11\n")

        def transport(_body):
            raise AssertionError("費用台帳が壊れているのに Grok を呼んだ")

        code, out, rows, _runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertEqual(len(rows), 2)
        raw = open(self.runs, encoding="utf-8").read()
        self.assertIn("費用記録が読めない", raw)
        self.assertIn("費用記録が読めない", out)

        m.append_runs([{
            "started_at_utc": "2026-12-02T00:00:00Z",
            "cost_in_usd_ticks": "-5",
        }], self.runs + ".neg")
        # 負の ticks は別ファイルで month_spent が拒否する。
        with self.assertRaises(m.CostLedgerError):
            m.month_spent_usd(m.read_runs(self.runs + ".neg"), "2026-12")

    def test_truncated_json_is_no_rows_and_exit_stays_zero(self):
        class _Trunc(_Client):
            def create(self, **kwargs):
                self.calls += 1
                self.kwargs = kwargs
                content = type("C", (), {"text": "[{\"ticker\":"})()
                return type("M", (), {"content": [content], "model": "claude-sonnet-4-6"})()

        code, _out, rows, runs = self.drive(_Trunc([]))
        self.assertIsNone(code)
        self.assertEqual(rows, [])
        claude = [r for r in runs if r["strategy_tag"] == "llm_catalyst"][0]
        self.assertEqual(claude["status"], "no_rows")
        self.assertEqual(claude["grok_truncated"], "")

    def _grok_body(self, text, **extra):
        body = {
            "model": "grok-4.7",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": text},
            ]}],
            "usage": {"cost_in_usd_ticks": 7},
        }
        body.update(extra)
        return body

    def test_rows_only_for_completed_or_missing_status(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        cases = [
            ({"status": "completed"}, True, "ok", "false", ""),
            ({}, True, "ok", "", ""),
            ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
             False, "error", "true", "status=incomplete"),
            ({"status": "failed"}, False, "error", "", "status=failed"),
            ({"status": "cancelled"}, False, "error", "", "status=cancelled"),
            ({"status": "in_progress"}, False, "error", "", "status=in_progress"),
            ({"status": "weird"}, False, "error", "", "status=unexpected"),
        ]
        for extra, makes_rows, status, truncated, reason in cases:
            for path in (self.log, self.runs):
                if os.path.exists(path):
                    os.remove(path)

            def transport(_body, extra=extra):
                return self._grok_body(json.dumps([self.pred()]), **extra)

            code, out, rows, runs = self.drive(_Client([self.pred()]), transport)
            self.assertIsNone(code, extra)
            grok_rows = [r for r in rows if r["strategy_tag"] == "grok_catalyst"]
            self.assertEqual(len(grok_rows) == 2, makes_rows, extra)
            grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
            self.assertEqual(grok["status"], status, extra)
            self.assertEqual(grok["grok_truncated"], truncated, extra)
            self.assertEqual(grok["reason"], reason, extra)
            self.assertNotIn("weird", out)
            self.assertNotIn("weird", grok["reason"])
            if extra.get("status") == "incomplete":
                self.assertEqual(grok["grok_incomplete_reason"], "max_output_tokens")

    def test_bad_ticker_types_write_no_grok_rows(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        good = {
            "ticker": "NVDA", "lean": "up", "score": 0.72, "direction": "up",
            "catalyst_type": "earnings", "thesis": "材料",
        }
        amd = dict(good, ticker="AMD")
        payloads = [
            [good, {"ticker": ["AMD"], "lean": "up", "score": 0.8, "direction": "up"}, amd],
            [good, {"ticker": {"sym": "AMD"}, "lean": "up", "score": 0.8, "direction": "up"}, amd],
            [good, {"ticker": 1, "lean": "up", "score": 0.8, "direction": "up"}, amd],
            [good, {"ticker": None, "lean": "up", "score": 0.8, "direction": "up"}, amd],
        ]
        saved = m.build_context

        def ctx(pairs, daily):
            base = {"bucket": "semis", "chg_1d": 1.0, "chg_5d": -2.0,
                    "chg_20d": 3.5, "last_close": 100.0, "news": ["headline"]}
            return {"NVDA": dict(base), "AMD": dict(base)}

        m.build_context = ctx
        try:
            for payload in payloads:
                for path in (self.log, self.runs):
                    if os.path.exists(path):
                        os.remove(path)

                def transport(_body, payload=payload):
                    return self._grok_body(json.dumps(payload))

                code, out, rows, runs = self.drive(_Client([good]), transport)
                self.assertIsNone(code)
                self.assertFalse(any(r["strategy_tag"] == "grok_catalyst" for r in rows), payload)
                self.assertEqual(
                    [r["ticker"] for r in rows],
                    ["NVDA", "NVDA"],
                )
                grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
                self.assertEqual(grok["status"], "error")
                self.assertEqual(grok["reason"], "TypeError")
                self.assertNotIn("AMD", grok["reason"])
                self.assertNotIn("unhashable", out)
        finally:
            m.build_context = saved

    def test_out_of_list_tickers_are_counted_on_stdout_only(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        outside = ("ZZZZ", "QQQQ")

        def body_for(items):
            return self._grok_body(json.dumps(items), status="completed")

        code, clean_out, clean_rows, clean_runs = self.drive(
            _Client([self.pred()]),
            lambda _body: body_for([self.pred()]),
        )
        self.assertIsNone(code)
        self.assertNotIn("銘柄リスト外", clean_out)

        for path in (self.log, self.runs):
            os.remove(path)
        mixed = [self.pred(), self.pred(ticker="ZZZZ"), self.pred(ticker="QQQQ")]
        code, out, rows, runs = self.drive(
            _Client(mixed),
            lambda _body: body_for(mixed),
        )
        self.assertIsNone(code)
        self.assertEqual(rows, clean_rows)
        self.assertEqual(runs, clean_runs)
        self.assertIn("[llm_catalyst] 銘柄リスト外のticker: 2件を除外", out)
        self.assertIn("[grok_catalyst] 銘柄リスト外のticker: 2件を除外", out)
        for name in (self.ticker, *outside):
            self.assertNotIn(name, out)
        log_text = open(self.log, encoding="utf-8").read()
        runs_text = open(self.runs, encoding="utf-8").read()
        self.assertNotIn("銘柄リスト外", log_text)
        self.assertNotIn("銘柄リスト外", runs_text)
        for name in outside:
            self.assertNotIn(name, log_text)
            self.assertNotIn(name, runs_text)

    def test_valid_claude_rows_keep_previous_fields(self):
        code, _out, rows, _runs = self.drive(_Client([
            self.pred(),
            self.pred(ticker="ZZZZ"),
        ]))
        self.assertIsNone(code)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["pred_id"], f"2026-12-23-{self.ticker}-1d")
        self.assertEqual(rows[0]["strategy_tag"], "llm_catalyst")
        self.assertEqual(rows[0]["lean"], "up")
        self.assertEqual(rows[0]["score"], "0.72")
        self.assertEqual(rows[0]["direction"], "up")
        self.assertEqual(rows[0]["thesis"], "材料")
        self.assertEqual(rows[0]["notes"], f"model={m.MODEL}")
        self.assertEqual(rows[1]["horizon"], "3d")
        self.assertEqual(rows[1]["direction"], "flat")
        self.assertEqual(rows[1]["score"], "0.72")

    def test_disallowed_incomplete_reason_does_not_break_the_csv(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        noisy = ("行\n" * 2500)
        self.assertGreaterEqual(len(noisy), 5000)

        def transport(_body):
            return self._grok_body(
                json.dumps([self.pred()]),
                status="incomplete",
                incomplete_details={"reason": noisy},
            )

        code, out, rows, runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertFalse(any(r["strategy_tag"] == "grok_catalyst" for r in rows))
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "error")
        self.assertEqual(grok["reason"], "status=incomplete")
        self.assertEqual(grok["grok_truncated"], "true")
        self.assertEqual(grok["grok_incomplete_reason"], "")
        with open(self.runs, newline="", encoding="utf-8") as f:
            parsed = list(csv.reader(f))
        self.assertEqual(len(parsed), 3)
        self.assertNotIn(noisy, open(self.runs, encoding="utf-8").read())
        self.assertNotIn("行\n行", out)

    def test_ticks_without_readable_started_at_stops_only_grok(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        header = (
            "recorded_at_utc,session_date,strategy_tag,status,reason,"
            "cost_in_usd_ticks,estimated_cost_usd,estimate_counts,"
            "model_requested,model_returned,prompt_sha256,started_at_utc,"
            "finished_at_utc,tools_specified,x_search_calls,web_search_calls,citation_count"
        )
        self.assertEqual(len(header.split(",")), 17)
        with open(self.runs, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header.split(","))
            w.writeheader()
            w.writerow({
                "strategy_tag": "grok_catalyst",
                "status": "ok",
                "cost_in_usd_ticks": "10",
                "estimate_counts": "no",
                "started_at_utc": "",
            })
        called = {"n": 0}

        def transport(_body):
            called["n"] += 1
            return self._grok_body(json.dumps([self.pred()]), status="completed")

        code, out, rows, _runs = self.drive(_Client([self.pred()]), transport)
        self.assertIsNone(code)
        self.assertEqual(called["n"], 0)
        self.assertEqual([r["strategy_tag"] for r in rows], ["llm_catalyst", "llm_catalyst"])
        self.assertIn("費用記録が読めない", out)

    def test_old_headers_and_empty_ticks_do_not_stop_grok(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        header17 = (
            "recorded_at_utc,session_date,strategy_tag,status,reason,"
            "cost_in_usd_ticks,estimated_cost_usd,estimate_counts,"
            "model_requested,model_returned,prompt_sha256,started_at_utc,"
            "finished_at_utc,tools_specified,x_search_calls,web_search_calls,citation_count"
        )
        headers = [header17, header17 + ",grok_called_at_utc"]
        self.assertEqual(len(headers[1].split(",")), 18)
        for header in headers:
            for path in (self.log, self.runs):
                if os.path.exists(path):
                    os.remove(path)
            with open(self.runs, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header.split(","))
                w.writeheader()
                w.writerow({
                    "strategy_tag": "grok_catalyst",
                    "cost_in_usd_ticks": "10",
                    "started_at_utc": "2026-12-01T00:00:00Z",
                    "estimate_counts": "no",
                })
                w.writerow({
                    "strategy_tag": "llm_catalyst",
                    "cost_in_usd_ticks": "",
                    "started_at_utc": "",
                    "estimate_counts": "",
                })
            called = {"n": 0}

            def transport(_body):
                called["n"] += 1
                return self._grok_body(json.dumps([self.pred()]), status="completed")

            code, _out, rows, _runs = self.drive(_Client([self.pred()]), transport)
            self.assertIsNone(code, header)
            self.assertEqual(called["n"], 1, header)
            self.assertEqual(len([r for r in rows if r["strategy_tag"] == "grok_catalyst"]), 2, header)

    def test_estimate_without_readable_started_at_stops_only_grok(self):
        """ticks が空で見込みがある行は、started_at が読めなければ Grok だけ止める。

        費用も見込みも無い行は、started_at が読めなくても Grok を止めない。
        """
        os.environ["XAI_API_KEY"] = "unit-test-key"
        header = (
            "recorded_at_utc,session_date,strategy_tag,status,reason,"
            "cost_in_usd_ticks,estimated_cost_usd,estimate_counts,"
            "model_requested,model_returned,prompt_sha256,started_at_utc,"
            "finished_at_utc,tools_specified,x_search_calls,web_search_calls,citation_count"
        )

        def write_row(**fields):
            for path in (self.log, self.runs):
                if os.path.exists(path):
                    os.remove(path)
            with open(self.runs, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header.split(","))
                w.writeheader()
                w.writerow(fields)

        def transport_factory(called):
            def transport(_body):
                called["n"] += 1
                return self._grok_body(json.dumps([self.pred()]), status="completed")
            return transport

        for started_at in ("", "garbage"):
            write_row(
                strategy_tag="grok_catalyst",
                status="ok",
                cost_in_usd_ticks="",
                estimated_cost_usd="19.95",
                estimate_counts="yes",
                started_at_utc=started_at,
            )
            called = {"n": 0}
            code, out, rows, _runs = self.drive(
                _Client([self.pred()]), transport_factory(called),
            )
            self.assertIsNone(code, started_at)
            self.assertEqual(called["n"], 0, started_at)
            self.assertEqual(
                [r["strategy_tag"] for r in rows],
                ["llm_catalyst", "llm_catalyst"],
                started_at,
            )
            self.assertIn("費用記録が読めない", out)

        write_row(
            strategy_tag="llm_catalyst",
            cost_in_usd_ticks="",
            estimated_cost_usd="",
            estimate_counts="",
            started_at_utc="garbage",
        )
        called = {"n": 0}
        code, out, rows, _runs = self.drive(
            _Client([self.pred()]), transport_factory(called),
        )
        self.assertIsNone(code)
        self.assertEqual(called["n"], 1)
        self.assertEqual(len([r for r in rows if r["strategy_tag"] == "grok_catalyst"]), 2)
        self.assertNotIn("費用記録が読めない", out)

    def test_completed_response_is_not_truncated(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            return self._grok_body(
                json.dumps([self.pred()]),
                status="completed",
                incomplete_details=None,
            )

        _code, _out, _rows, runs = self.drive(_Client([self.pred()]), transport)
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        self.assertEqual(grok["status"], "ok")
        self.assertEqual(grok["grok_truncated"], "false")
        self.assertEqual(grok["grok_incomplete_reason"], "")

    def test_missing_status_leaves_truncation_blank(self):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body):
            body = self._grok_body(json.dumps([self.pred()]))
            self.assertNotIn("status", body)
            return body

        _code, _out, rows, runs = self.drive(_Client([self.pred()]), transport)
        grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
        claude = [r for r in runs if r["strategy_tag"] == "llm_catalyst"][0]
        self.assertEqual(grok["grok_truncated"], "")
        self.assertEqual(grok["grok_incomplete_reason"], "")
        self.assertEqual(claude["grok_truncated"], "")
        self.assertEqual(
            [r["strategy_tag"] for r in rows if r["strategy_tag"] == "llm_catalyst"],
            ["llm_catalyst", "llm_catalyst"],
        )


# 期待値は #7 マージ前の main c02fa9d（c02fa9d75e1433c84f755b569b9d506f70f2a398）の
# llm_daily_loop.py を、下の3入力で実行して保存した。git の履歴は見ない。
_THREE_CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "three_cases_c02fa9d.json"
_THREE_CASES = json.loads(_THREE_CASES_PATH.read_text(encoding="utf-8"))


class ClaudeMatchesMainTest(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for name in ("fetch_daily", "fetch_intraday", "build_context"):
            self._saved[name] = getattr(m, name)
        m.fetch_daily = lambda tickers: {}
        m.fetch_intraday = lambda tickers: {}
        names = [t for t, _ in m.load_watchlist()]
        self.a, self.b = names[0], names[1]
        base = {"bucket": "semis", "chg_1d": 1.0, "chg_5d": -2.0,
                "chg_20d": 3.5, "last_close": 100.0, "news": ["headline"]}
        self.ctx = {self.a: dict(base), self.b: dict(base)}
        m.build_context = lambda pairs, daily: self.ctx
        self._anthropic = os.environ.pop("ANTHROPIC_API_KEY", None)
        self._xai = os.environ.pop("XAI_API_KEY", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "log.csv")
        self.runs = os.path.join(self.tmp.name, "runs.csv")
        self.now = dt.datetime(2026, 12, 23, 8, 0, tzinfo=m.ET)

    def tearDown(self):
        for name, fn in self._saved.items():
            setattr(m, name, fn)
        if self._anthropic is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = self._anthropic
        if self._xai is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = self._xai
        self.tmp.cleanup()

    def pred(self, **kw):
        base = {
            "ticker": self.a, "lean": "up", "score": 0.72, "direction": "up",
            "catalyst_type": "earnings", "thesis": "材料",
        }
        base.update(kw)
        return base

    def drive(self, payload):
        os.environ["XAI_API_KEY"] = "unit-test-key"

        def transport(_body, payload=payload):
            return {
                "model": "grok-4.7",
                "status": "completed",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps(payload)},
                ]}],
                "usage": {"cost_in_usd_ticks": 3},
            }

        buf = io.StringIO()
        code = None
        with redirect_stdout(buf):
            try:
                m.main(
                    now=self.now, clock=lambda: self.now,
                    anthropic_client=_Client(payload), xai_transport=transport,
                    log_path=self.log, runs_path=self.runs,
                )
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue(), m.read_log(self.log), m.read_runs(self.runs)

    def test_three_cases_match_main_rows_and_exit(self):
        """ticker が null、ticker 欠落、score がリスト。行数・全列・exit は c02fa9d の期待値。"""
        self.assertEqual(
            _THREE_CASES["source_commit"],
            "c02fa9d75e1433c84f755b569b9d506f70f2a398",
        )
        other = {
            "ticker": None, "lean": "up", "score": 0.80, "direction": "up",
            "catalyst_type": "earnings", "thesis": "別",
        }
        missing = dict(other)
        del missing["ticker"]
        listed = self.pred(ticker=self.b, score=[0.2, 0.3])
        cases = [
            ("ticker_null", [self.pred(), other]),
            ("ticker_missing", [self.pred(), missing]),
            ("score_list", [self.pred(), listed]),
        ]
        expected_by_name = {case["name"]: case for case in _THREE_CASES["cases"]}
        self.assertEqual(set(expected_by_name), {"ticker_null", "ticker_missing", "score_list"})
        for name, payload in cases:
            for path in (self.log, self.runs):
                if os.path.exists(path):
                    os.remove(path)
            code, _out, rows, runs = self.drive(payload)
            expected = expected_by_name[name]
            claude = [r for r in rows if r["strategy_tag"] == "llm_catalyst"]
            self.assertEqual(code, expected["exit_code"], name)
            self.assertEqual(len(claude), expected["row_count"], name)
            self.assertEqual(claude, expected["rows"], name)
            grok_rows = [r for r in rows if r["strategy_tag"] == "grok_catalyst"]
            self.assertEqual(grok_rows, [], name)
            grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
            self.assertEqual(grok["status"], "error", name)
            self.assertEqual(grok["reason"], "TypeError", name)

    def test_unhashable_ticker_and_non_dict_do_not_crash_claude(self):
        payloads = [
            [self.pred(), {"ticker": ["NOPE"], "lean": "up", "score": 0.8, "direction": "up"},
             self.pred(ticker=self.b)],
            [self.pred(), {"ticker": {"sym": "NOPE"}, "lean": "up", "score": 0.8, "direction": "up"},
             self.pred(ticker=self.b)],
            [self.pred(), "junk", self.pred(ticker=self.b)],
        ]
        for payload in payloads:
            for path in (self.log, self.runs):
                if os.path.exists(path):
                    os.remove(path)
            code, _out, rows, runs = self.drive(payload)
            self.assertIsNone(code, payload)
            claude = [r for r in rows if r["strategy_tag"] == "llm_catalyst"]
            self.assertEqual([r["ticker"] for r in claude], [self.a, self.a, self.b, self.b], payload)
            self.assertEqual(claude[0]["score"], "0.72", payload)
            self.assertFalse(any(r["strategy_tag"] == "grok_catalyst" for r in rows), payload)
            grok = [r for r in runs if r["strategy_tag"] == "grok_catalyst"][0]
            self.assertEqual(grok["status"], "error", payload)
            self.assertEqual(grok["reason"], "TypeError", payload)


class LedgerWhitespaceTest(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for name in ("fetch_daily", "fetch_intraday", "build_context"):
            self._saved[name] = getattr(m, name)
        m.fetch_daily = lambda tickers: {}
        m.fetch_intraday = lambda tickers: {}
        ticker, bucket = m.load_watchlist()[0]
        self.ticker = ticker

        def ctx(pairs, daily):
            return {ticker: {
                "bucket": bucket, "chg_1d": 1.0, "chg_5d": -2.0,
                "chg_20d": 3.5, "last_close": 100.0, "news": ["headline"],
            }}

        m.build_context = ctx
        self._xai = os.environ.pop("XAI_API_KEY", None)
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "log.csv")
        self.runs = os.path.join(self.tmp.name, "runs.csv")
        self.now = dt.datetime(2026, 12, 23, 8, 0, tzinfo=m.ET)

    def tearDown(self):
        for name, fn in self._saved.items():
            setattr(m, name, fn)
        if self._xai is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = self._xai
        self.tmp.cleanup()

    def _drive(self, started_at):
        os.environ["XAI_API_KEY"] = "unit-test-key"
        header = (
            "recorded_at_utc,session_date,strategy_tag,status,reason,"
            "cost_in_usd_ticks,estimated_cost_usd,estimate_counts,"
            "model_requested,model_returned,prompt_sha256,started_at_utc,"
            "finished_at_utc,tools_specified,x_search_calls,web_search_calls,citation_count"
        )
        with open(self.runs, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header.split(","))
            w.writeheader()
            w.writerow({
                "strategy_tag": "grok_catalyst",
                "cost_in_usd_ticks": "199500000000",
                "started_at_utc": started_at,
                "estimate_counts": "no",
            })
        called = {"n": 0}

        def transport(_body):
            called["n"] += 1
            return {
                "model": "grok-4.7", "status": "completed",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps([{
                        "ticker": self.ticker, "lean": "up", "score": 0.72,
                        "direction": "up", "catalyst_type": "earnings", "thesis": "材料",
                    }])},
                ]}],
                "usage": {"cost_in_usd_ticks": 3},
            }

        buf = io.StringIO()
        with redirect_stdout(buf):
            m.main(
                now=self.now, clock=lambda: self.now,
                anthropic_client=_Client([]), xai_transport=transport,
                log_path=self.log, runs_path=self.runs,
            )
        return called["n"], buf.getvalue()

    def test_padded_current_month_counts_and_previous_month_does_not(self):
        calls, out = self._drive(" \t2026-12-01T00:00:00Z\t ")
        self.assertEqual(calls, 0)
        self.assertIn("当月累計", out)
        self.assertNotIn("費用記録が読めない", out)
        for path in (self.log, self.runs):
            os.remove(path)
        calls, out = self._drive("\t2026-11-30T23:59:59Z ")
        self.assertEqual(calls, 1, out)
        self.assertNotIn("当月累計", out)


if __name__ == "__main__":
    unittest.main()
