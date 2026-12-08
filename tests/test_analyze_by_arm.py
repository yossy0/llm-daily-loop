"""strategy_tag 別集計と、高い t を採用しないことの検証。"""
from __future__ import annotations

import io
import contextlib
import math

import analyze_predlog
from analyze_predlog import arm_difference, tstat


def _row(day, tag, horizon, lean, direction, raw, net):
    return {
        "session_date": day,
        "horizon": horizon,
        "strategy_tag": tag,
        "lean": lean,
        "direction": direction,
        "score": "0.80",
        "raw_return_pct": f"{raw:+.2f}",
        "net_return_pct": f"{net:+.2f}",
        "return_pct": f"{net:+.2f}",
    }


def test_arm_difference_is_grok_minus_llm():
    rows = []
    # セッション差: day1 = 3-1 = +2、day2 = 1-1 = 0。平均 1、t = 1。
    # クロスセクション差: 両日とも grok のスプレッド 4、llm のスプレッド 2。差は 2, 2。t = 0。
    for day, llm_net, grok_net in (("2026-03-02", 1.0, 3.0), ("2026-03-03", 1.0, 1.0)):
        for tag, net, up_raw, dn_raw in (
            ("llm_catalyst", llm_net, 1.0, -1.0),
            ("grok_catalyst", grok_net, 2.0, -2.0),
        ):
            rows.append(_row(day, tag, "1d", "up", "up", up_raw, net))
            rows.append(_row(day, tag, "1d", "down", "down", dn_raw, net))
    session_diffs, cross_diffs = arm_difference(rows, "1d")
    assert session_diffs == [2.0, 0.0]
    assert cross_diffs == [2.0, 2.0]
    assert abs(tstat(session_diffs) - 1.0) < 1e-9
    assert tstat(cross_diffs) == 0.0
    # 3d が無ければ差のリストは空（参考側を主検定に混ぜない）。
    assert arm_difference(rows, "3d") == ([], [])


def test_does_not_adopt_the_higher_t():
    rows = []
    for day in ("2026-03-02", "2026-03-03"):
        for horizon, raw in (("1d", 1.0), ("3d", 5.0)):
            rows.append(_row(day, "llm_catalyst", horizon, "up", "up", raw, raw))
            rows.append(_row(day, "llm_catalyst", horizon, "down", "down", -raw, raw))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        # main と同じ分岐を通す。
        import sys
        import tempfile
        import csv
        import os
        cols = list(rows[0].keys())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "log.csv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            argv = sys.argv[:]
            sys.argv = ["analyze_predlog.py", path]
            try:
                analyze_predlog.main()
            finally:
                sys.argv = argv
    text = buf.getvalue()
    assert "高い方を採用" not in text
    assert "主検定は" in text
    assert "3d は参考値" in text
    # 1d と 3d のセクション本体は残る。スプレッド行は horizon ごとに1本。
    assert text.count("long-short スプレッド") == 2
