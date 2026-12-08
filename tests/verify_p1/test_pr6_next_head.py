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
CODE = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else BRANCH


def _row(**kw):
    base = {
        "pred_id": "",
        "session_date": "",
        "ticker": "AAA",
        "strategy_tag": "llm_catalyst",
        "lean": "up",
        "score": "0.70",
        "direction": "flat",
        "horizon": "1d",
        "net_return_pct": "",
        "raw_return_pct": "",
    }
    base.update(kw)
    return base


def _write(rows, path: Path):
    fields = ["pred_id", "session_date", "ticker", "strategy_tag", "lean", "score",
              "direction", "horizon", "net_return_pct", "return_pct", "raw_return_pct"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run(path: Path) -> str:
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(path)],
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
             return_pct="+1.00", raw_return_pct="+1.00"),
        _row(pred_id="2026-07-17-AAA-1d", session_date="2026-07-17", ticker="AAA",
             strategy_tag="llm_catalyst", direction="up", net_return_pct="-2.00",
             return_pct="-2.00", raw_return_pct="-1.00", lean="down"),
    ]
    text = _run(_write_and_return(rows, tmp_path / "ws.csv"))
    # 空白の有無でアームが割れず、トレード 2 件が llm_catalyst 一つに入る。
    assert "トレード単位 (n=2)" in text
    assert "トレード単位 (n=1)" not in text
    assert "strategy_tag =  llm_catalyst" not in text

    html = (CODE / "docs" / "index.html").read_text(encoding="utf-8")
    script = html.split("<script>", 1)[1].split("fetch(", 1)[0]
    node = r"""
const api = new Function(process.env.SRC + `
  return { tagOf, armList, setData(d){ DATA = d; } };
`);
const apiObj = api();
const rows = [
  {strategy_tag:' llm_catalyst ', horizon:'1d', pred_id:'a', direction:'up', lean:'up', score:'0.7', net_return_pct:'1', raw_return_pct:'1'},
  {strategy_tag:'llm_catalyst', horizon:'1d', pred_id:'b', direction:'up', lean:'up', score:'0.7', net_return_pct:'1', raw_return_pct:'1'},
];
apiObj.setData(rows);
const arms = apiObj.armList();
const matched = rows.filter(r => apiObj.tagOf(r) === 'llm_catalyst');
if (arms.length !== 1 || arms[0] !== 'llm_catalyst' || matched.length !== 2) {
  console.log(JSON.stringify({arms, matched: matched.length}));
  process.exit(1);
}
console.log('ok');
"""
    import os, subprocess
    proc = subprocess.run(
        ["node", "-e", node],
        capture_output=True, text=True, check=False,
        env={**os.environ, "SRC": script},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_js_dedupe_rows_matches_python():
    """同じ重複行を Python と node の dedupeRows に渡し、残す行と件数が一致する。"""
    import analyze_predlog as az
    rows = [
        {"pred_id": "P", "strategy_tag": " llm_catalyst ", "net_return_pct": "+1.00"},
        {"pred_id": "P", "strategy_tag": "llm_catalyst", "net_return_pct": "+99.00"},
        {"pred_id": "P", "strategy_tag": "grok_catalyst", "net_return_pct": "+3.00"},
        {"pred_id": "P", "strategy_tag": "grok_catalyst", "net_return_pct": "+99.00"},
    ]
    kept, dropped = az.dedupe_rows(rows)
    html = (CODE / "docs" / "index.html").read_text(encoding="utf-8")
    script = html.split("<script>", 1)[1].split("\nfetch(", 1)[0]
    node = r"""
const api = new Function(process.env.SRC + `
  return { dedupeRows, tagOf };
`);
const apiObj = api();
const rows = JSON.parse(process.env.ROWS);
const d = apiObj.dedupeRows(rows);
console.log(JSON.stringify({
  dropped: d.dropped,
  nets: d.kept.map(r => apiObj.tagOf(r) + ':' + r.net_return_pct),
}));
"""
    import json as _json
    import os
    import subprocess
    proc = subprocess.run(
        ["node", "-e", node],
        capture_output=True, text=True, check=False,
        env={**os.environ, "SRC": script, "ROWS": _json.dumps(rows)},
    )
    assert proc.returncode == 0, proc.stderr
    got = _json.loads(proc.stdout.strip().splitlines()[-1])
    assert dropped == 2
    assert got["dropped"] == dropped
    assert got["nets"] == ["llm_catalyst:+1.00", "grok_catalyst:+3.00"]
    assert [az.strategy_tag_of(r) + ":" + r["net_return_pct"] for r in kept] == got["nets"]


def test_incalculable_and_n0_notation_match_between_python_and_js():
    """「計算不能」と n=0 の表記が Python と JS で同じ。"""
    py = (CODE / "analyze_predlog.py").read_text(encoding="utf-8")
    js = (CODE / "docs" / "index.html").read_text(encoding="utf-8")
    assert "計算不能" in py and "計算不能" in js
    # かっこ付きとなしが分かれない。
    py_mark = "（計算不能）" in py
    js_mark = "（計算不能）" in js
    assert py_mark == js_mark
    assert ("n=0" in py and "n=0" in js) or ("n=0日" in py and "n=0日" in js)
