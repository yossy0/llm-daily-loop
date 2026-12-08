"""次の修正コミットで入る予定の期待値（CoS 決定）。

このファイルは #6 の次 HEAD で判定する。9743678 では未判定。
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))


def _row(**kw):
    base = {
        "pred_id": kw.get("pred_id", ""),
        "session_date": kw["session_date"],
        "ticker": kw.get("ticker", "AAA"),
        "strategy_tag": kw.get("strategy_tag", "llm_catalyst"),
        "lean": kw.get("lean", "up"),
        "score": "0.70",
        "direction": kw.get("direction", "flat"),
        "horizon": "1d",
        "net_return_pct": "",
        "raw_return_pct": kw.get("raw_return_pct", ""),
    }
    return base


def _write(rows, path: Path):
    fields = ["pred_id", "session_date", "ticker", "strategy_tag", "lean", "score",
              "direction", "horizon", "net_return_pct", "raw_return_pct"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run(path: Path) -> str:
    proc = subprocess.run(
        [sys.executable, str(BRANCH / "analyze_predlog.py"), str(path)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_near_zero_cross_section_is_incalculable_exact_zero_stays(tmp_path):
    """sd が 0 でない極小分散は「■ 4」で計算不能。sd がちょうど 0 のときは t=+0.00。"""
    days = ["2026-07-16", "2026-07-17", "2026-07-20", "2026-07-21"]
    ups = ["0.001", "0.0010000000000002", "0.0009999999999999", "0.0010000000000001"]
    rows = []
    for day, up in zip(days, ups):
        rows.append(_row(pred_id=f"{day}-U", session_date=day, ticker="U", lean="up",
                         raw_return_pct=up))
        rows.append(_row(pred_id=f"{day}-D", session_date=day, ticker="D", lean="down",
                         raw_return_pct="0"))
    text = _run(_write_and_return(rows, tmp_path / "near.csv"))
    section = text.split("■ 4.", 1)[1].split("■", 1)[0]
    assert "計算不能" in section
    assert "e+" not in section.lower()

    exact = []
    for day in days[:2]:
        exact.append(_row(pred_id=f"{day}-U", session_date=day, ticker="U", lean="up",
                          raw_return_pct="+1.00"))
        exact.append(_row(pred_id=f"{day}-D", session_date=day, ticker="D", lean="down",
                          raw_return_pct="-1.00"))
    exact_text = _run(_write_and_return(exact, tmp_path / "zero.csv"))
    assert "t=+0.00" in exact_text
    assert "long-short スプレッド" in exact_text
    assert "(n=2日)" in exact_text


def _write_and_return(rows, path):
    _write(rows, path)
    return path


def test_strategy_tag_whitespace_trimmed_in_python_and_js(tmp_path):
    """Python と JS の両方で strategy_tag の前後空白を除く。"""
    rows = [
        _row(pred_id="2026-07-16-AAA-1d", session_date="2026-07-16", ticker="AAA",
             strategy_tag=" llm_catalyst ", direction="up", net_return_pct="+1.00",
             raw_return_pct="+1.00"),
        _row(pred_id="2026-07-17-AAA-1d", session_date="2026-07-17", ticker="AAA",
             strategy_tag=" llm_catalyst ", direction="up", net_return_pct="-2.00",
             raw_return_pct="-1.00", lean="down"),
    ]
    text = _run(_write_and_return(rows, tmp_path / "ws.csv"))
    assert "strategy_tag = llm_catalyst" in text or "llm_catalyst" in text
    assert " llm_catalyst " not in text.split("読込:", 1)[-1]

    html = (BRANCH / "docs" / "index.html").read_text(encoding="utf-8")
    # 行フィルタが trim 済みのタグと比較していること。
    assert "(r.strategy_tag||'').trim()" in html or "(r.strategy_tag || '').trim()" in html


def test_js_dedupe_rows_has_one_author_test():
    """次の修正で、JS の dedupeRows を見るテストが作者側に 1 件ある。"""
    hits = []
    for path in (BRANCH / "tests").rglob("*.py"):
        if "verify_p1" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if "dedupeRows" in text:
            hits.append(path.name)
    assert len(hits) == 1, hits


def test_incalculable_and_n0_notation_match_between_python_and_js():
    """「計算不能」と n=0 の表記が Python と JS で同じ。"""
    py = (BRANCH / "analyze_predlog.py").read_text(encoding="utf-8")
    js = (BRANCH / "docs" / "index.html").read_text(encoding="utf-8")
    assert "計算不能" in py and "計算不能" in js
    # かっこ付きとなしが分かれない。
    py_mark = "（計算不能）" in py
    js_mark = "（計算不能）" in js
    assert py_mark == js_mark
    assert ("n=0" in py and "n=0" in js) or ("n=0日" in py and "n=0日" in js)
