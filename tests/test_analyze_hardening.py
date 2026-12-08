"""重複行の除外と、表示用 t の計算不能。既存テストの期待は変えない。"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import analyze_predlog
from analyze_predlog import dedupe_rows, tstat, tstat_or_none

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "docs" / "predictions_log.csv"
HTML = ROOT / "docs" / "index.html"

_SPREAD_RE = re.compile(
    r"long-short スプレッド.*?平均\s*([+-]?\d+(?:\.\d+)?)%"
    r"\s+t=([+-]?\d+(?:\.\d+)?)\s+\(n=(\d+)日\)"
)
_PLUS_RE = re.compile(r"プラスの日:\s*(\d+)/(\d+)")


def _js_eval(fn_name, values):
    text = HTML.read_text(encoding="utf-8")
    start = text.index("function mean(")
    end = text.index("function pct(")
    src = text[start:end]
    script = src + f"\nprocess.stdout.write(JSON.stringify({fn_name}({json.dumps(values)})));\n"
    out = subprocess.check_output(["node", "-e", script], text=True)
    return json.loads(out)


def _spreads(stdout):
    found = list(_SPREAD_RE.finditer(stdout))
    plus = list(_PLUS_RE.finditer(stdout))
    return [
        (m.group(1), m.group(2), int(m.group(3)), int(p.group(1)), int(p.group(2)))
        for m, p in zip(found, plus)
    ]


def _run_main(path):
    argv = sys.argv[:]
    sys.argv = ["analyze_predlog.py", str(path)]
    buf = io.StringIO()
    try:
        with io.StringIO() if False else contextlib_stdout(buf):
            analyze_predlog.main()
    finally:
        sys.argv = argv
    return buf.getvalue()


def contextlib_stdout(buf):
    import contextlib
    return contextlib.redirect_stdout(buf)


def test_current_log_has_no_duplicate_keys_and_same_cross_section():
    with LOG.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4382
    kept, dropped = dedupe_rows(rows)
    assert dropped == 0
    assert len(kept) == 4382
    text = _run_main(LOG)
    assert "重複行を除外: 0 件" in text
    got = _spreads(text)
    assert got[0] == ("+0.022", "+0.17", 43, 21, 43)
    assert got[1] == ("-0.396", "-1.77", 43, 17, 43)


def test_triplicated_csv_keeps_original_n_and_warns():
    with LOG.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    tripled = [dict(r) for r in rows for _ in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tripled.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(tripled)
        before = path.read_bytes()
        text = _run_main(path)
        assert path.read_bytes() == before
    assert f"重複行を除外: {4382 * 2} 件" in text
    got = _spreads(text)
    assert got[0] == ("+0.022", "+0.17", 43, 21, 43)
    assert got[1] == ("-0.396", "-1.77", 43, 17, 43)


def test_blank_pred_id_is_not_collapsed():
    rows = [
        {"strategy_tag": "llm_catalyst", "pred_id": "", "ticker": "A"},
        {"strategy_tag": "llm_catalyst", "pred_id": "", "ticker": "B"},
    ]
    kept, dropped = dedupe_rows(rows)
    assert dropped == 0
    assert [r["ticker"] for r in kept] == ["A", "B"]


def test_tiny_sd_is_undefined_and_matches_javascript():
    assert tstat([2.0, 2.0, 2.0]) == 0.0
    assert tstat([2.0]) == 0.0
    assert tstat([]) == 0.0
    cases = [
        [2.0, 2.0, 2.0],
        [2.0],
        [],
        [0.0, 1e-13],
        [0.0, 1.0, 2.0],
        [1.0, 1.0 + 5e-13, 1.0 - 5e-13],
    ]
    for values in cases:
        py = tstat_or_none(values)
        js = _js_eval("tstatOrNone", values)
        if py is None:
            assert js is None, values
        else:
            assert js is not None, values
            assert abs(py - js) < 1e-9, (values, py, js)
        if len(values) >= 2 and math.sqrt(
            sum((x - (sum(values) / len(values))) ** 2 for x in values) / (len(values) - 1)
        ) < 1e-12:
            assert py is None
    # sd が閾値より大きい系列は数値のまま。
    wide = tstat_or_none([0.0, 1e-6])
    assert wide is not None
    assert abs(wide - _js_eval("tstatOrNone", [0.0, 1e-6])) < 1e-6


def _capture_analyze(rows, label="t"):
    buf = io.StringIO()
    with contextlib_stdout(buf):
        analyze_predlog.analyze(rows, label)
    return buf.getvalue()


def _pair(day, lean, raw, tag="llm_catalyst", horizon="1d"):
    return {
        "pred_id": f"{day}-{lean}-{horizon}-{tag.strip() or 'x'}",
        "session_date": day,
        "horizon": horizon,
        "strategy_tag": tag,
        "lean": lean,
        "direction": "flat",
        "score": "0.40",
        "raw_return_pct": f"{raw:.16f}",
    }


def test_tiny_positive_sd_is_undefined_on_cross_section_line():
    ups = [0.001, 0.0010000000000002, 0.0009999999999999, 0.0010000000000001]
    days = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"]
    rows = []
    for day, up in zip(days, ups):
        rows.append(_pair(day, "up", up))
        rows.append(_pair(day, "down", 0.0))
    text = _capture_analyze(rows)
    line = next(ln for ln in text.splitlines() if "long-short スプレッド" in ln)
    assert "計算不能" in line
    assert "t=+0.00" not in line
    assert not re.search(r"t=[+-]?\d", line)


def test_single_day_cross_section_is_undefined():
    """クロスセクションが1日だけなら、JS と同じく t は計算不能。判定の ○× は平均の符号のまま。"""
    rows = [
        _pair("2026-03-02", "up", 1.0),
        _pair("2026-03-02", "down", -1.0),
    ]
    text = _capture_analyze(rows)
    line = next(ln for ln in text.splitlines() if "long-short スプレッド" in ln)
    assert "（計算不能）" in line
    assert "t=+0.00" not in line
    assert "(n=1日)" in line
    assert "平均 +2.000%" in line
    assert "○ 銘柄選択に実力あり" in text
    assert tstat([2.0]) == 0.0


def test_exact_zero_sd_still_prints_signed_zero():
    rows = []
    for day in ("2026-03-02", "2026-03-03"):
        rows.append(_pair(day, "up", 1.0))
        rows.append(_pair(day, "down", -1.0))
    text = _capture_analyze(rows)
    line = next(ln for ln in text.splitlines() if "long-short スプレッド" in ln)
    assert "t=+0.00" in line
    assert "(n=2日)" in line
    assert "計算不能" not in line


def test_spaced_strategy_tag_is_one_arm_in_python_and_javascript():
    rows = [
        {"strategy_tag": " llm_catalyst", "pred_id": "p1", "marker": 1},
        {"strategy_tag": "llm_catalyst", "pred_id": "p1", "marker": 2},
        {"strategy_tag": "grok_catalyst", "pred_id": "p1", "marker": 3},
    ]
    kept, dropped = dedupe_rows(rows)
    assert dropped == 1
    assert [r["marker"] for r in kept] == [1, 3]
    assert {analyze_predlog.strategy_tag_of(r) for r in kept} == {
        "llm_catalyst", "grok_catalyst",
    }
    text = HTML.read_text(encoding="utf-8")
    src = text[text.index("function mean("):text.index("function pct(")]
    script = src + (
        "\nconst rows = " + json.dumps(rows) + ";\n"
        "const d = dedupeRows(rows);\n"
        "process.stdout.write(JSON.stringify({"
        "dropped: d.dropped,"
        "markers: d.kept.map(r => r.marker),"
        "tags: d.kept.map(tagOf)"
        "}));\n"
    )
    got = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert got["dropped"] == 1
    assert got["markers"] == [1, 3]
    assert got["tags"] == ["llm_catalyst", "grok_catalyst"]

    days = ["2026-03-02", "2026-03-03"]
    mixed = []
    for day in days:
        mixed.append(_pair(day, "up", 1.0, " llm_catalyst"))
        mixed.append(_pair(day, "down", -1.0, "llm_catalyst"))
    buf = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "spaced.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            fields = list(mixed[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(mixed)
        before = path.read_bytes()
        argv = sys.argv[:]
        sys.argv = ["analyze_predlog.py", str(path)]
        try:
            with contextlib_stdout(buf):
                analyze_predlog.main()
        finally:
            sys.argv = argv
        assert path.read_bytes() == before
    out = buf.getvalue()
    assert out.count("【horizon = 1d】") == 1
    assert "strategy_tag =" not in out
