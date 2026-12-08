"""PR6 T9: strategy_tag 別集計、二重計上しない、1d 主検定、高い方を採用しない。"""
from __future__ import annotations

import csv
import io
import math
import os
import statistics
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import analyze_predlog as az

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))
CODE = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else BRANCH
MAIN_SHA = os.environ.get("VERIFY_MAIN_SHA", "1ce4e51da177b0c7b989274094ecadb97bf38319")


def _row(**kw):
    base = {
        "pred_id": "", "session_date": "", "ticker": "", "strategy_tag": "llm_catalyst",
        "lean": "up", "score": "0.70", "direction": "up", "horizon": "1d",
        "net_return_pct": "", "return_pct": "", "raw_return_pct": "", "hit": "TRUE",
    }
    base.update(kw)
    return base


def _t(values):
    if len(values) < 2:
        return 0.0
    sd = statistics.stdev(values)
    if not sd:
        return 0.0
    return statistics.mean(values) / (sd / math.sqrt(len(values)))


def test_arms_are_not_pooled_and_difference_t_is_grok_minus_claude(capsys):
    rows = []
    llm_nets = [1.0, 2.0, 3.0]
    grok_nets = [5.0, 7.0, 9.0]
    days = ["2026-07-16", "2026-07-17", "2026-07-20"]
    for i, day in enumerate(days):
        rows.append(_row(
            pred_id=f"{day}-AAA-1d", session_date=day, ticker="AAA",
            strategy_tag="llm_catalyst", lean="up", direction="up",
            net_return_pct=f"{llm_nets[i]:+.2f}", return_pct=f"{llm_nets[i]:+.2f}",
            raw_return_pct="+4.00", horizon="1d",
        ))
        rows.append(_row(
            pred_id=f"{day}-BBB-1d", session_date=day, ticker="BBB",
            strategy_tag="llm_catalyst", lean="down", direction="flat",
            net_return_pct="", raw_return_pct="+1.00", horizon="1d",
        ))
        rows.append(_row(
            pred_id=f"{day}-AAA-1d-grok_catalyst", session_date=day, ticker="AAA",
            strategy_tag="grok_catalyst", lean="up", direction="up",
            net_return_pct=f"{grok_nets[i]:+.2f}", return_pct=f"{grok_nets[i]:+.2f}",
            raw_return_pct="+10.00", horizon="1d",
        ))
        rows.append(_row(
            pred_id=f"{day}-BBB-1d-grok_catalyst", session_date=day, ticker="BBB",
            strategy_tag="grok_catalyst", lean="down", direction="flat",
            net_return_pct="", raw_return_pct="+1.00", horizon="1d",
        ))
        # 3d は参考。主検定の n に混ぜない。
        rows.append(_row(
            pred_id=f"{day}-AAA-3d", session_date=day, ticker="AAA",
            strategy_tag="llm_catalyst", direction="flat", horizon="3d",
            net_return_pct="+9.00", raw_return_pct="+9.00",
        ))

    buf = io.StringIO()
    with redirect_stdout(buf):
        az.main.__wrapped__ if False else None
        # CLI と同じ分岐を、ファイル経由で通す。
    path = _write(rows)
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(path)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    text = proc.stdout + proc.stderr
    assert proc.returncode == 0, text
    assert "高い方を採用" not in text
    assert "主検定" in text and "参考" in text
    # アームごとにトレード n=3。合算すると 6。
    assert "horizon = 1d | strategy_tag = llm_catalyst" in text
    assert "horizon = 1d | strategy_tag = grok_catalyst" in text
    llm_block = text.split("horizon = 1d | strategy_tag = llm_catalyst", 1)[1].split("horizon = ", 1)[0]
    grok_block = text.split("horizon = 1d | strategy_tag = grok_catalyst", 1)[1].split("horizon = ", 1)[0]
    assert "トレード単位 (n=3)" in llm_block
    assert "トレード単位 (n=3)" in grok_block
    assert "n=6" not in llm_block
    # クロスセクションはアーム内だけ。llm は +4-(+1)=+3、grok は +10-(+1)=+9。合算すると +6。
    assert "+3.000%" in llm_block
    assert "+9.000%" in grok_block
    diffs = [g - c for g, c in zip(grok_nets, llm_nets)]
    expected = _t(diffs)
    diff_block = text.split("アーム差", 1)[1]
    assert "grok_catalyst − llm_catalyst" in text or "grok_catalyst - llm_catalyst" in text
    one_d_lines = [ln for ln in diff_block.splitlines() if "horizon=1d" in ln and "セッション平均の差" in ln]
    assert one_d_lines, diff_block
    assert f"{expected:+.2f}" in one_d_lines[0]
    assert "主検定" in diff_block and "参考" in diff_block


def _write(rows):
    import tempfile
    fh = tempfile.NamedTemporaryFile("w", newline="", suffix=".csv", delete=False, encoding="utf-8")
    fields = sorted({k for r in rows for k in r})
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    fh.close()
    return Path(fh.name)


def test_pick_higher_t_is_gone_and_primary_is_1d():
    src = (CODE / "analyze_predlog.py").read_text(encoding="utf-8")
    assert "高い方を採用" not in src
    rows = [
        _row(pred_id="2026-07-16-AAA-1d", session_date="2026-07-16", ticker="AAA",
             horizon="1d", net_return_pct="+1.00", return_pct="+1.00", raw_return_pct="+1.00"),
        _row(pred_id="2026-07-17-AAA-1d", session_date="2026-07-17", ticker="AAA",
             horizon="1d", net_return_pct="-2.00", return_pct="-2.00", raw_return_pct="-2.00", lean="down"),
        _row(pred_id="2026-07-16-AAA-3d", session_date="2026-07-16", ticker="AAA",
             horizon="3d", direction="flat", net_return_pct="+4.00", return_pct="+4.00", raw_return_pct="+4.00"),
        _row(pred_id="2026-07-17-BBB-3d", session_date="2026-07-17", ticker="BBB",
             horizon="3d", direction="up", net_return_pct="-1.00", return_pct="-1.00", raw_return_pct="-1.00", lean="down"),
    ]
    path = _write(rows)
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(path)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    text = proc.stdout
    assert "高い方を採用" not in text
    assert "horizon=1d" in text and "主検定" in text
    assert "horizon=3d" in text and "参考" in text
    # 3d を主検定の位置に繰り上げていない。
    primary = text.split("主検定は", 1)[1].split("====", 1)[0]
    assert "horizon=1d" in primary
    assert primary.strip().startswith("horizon=1d") or "horizon=1d" in primary.split("参考", 1)[0]


def test_llm_catalyst_only_analyze_matches_main(tmp_path):
    """llm_catalyst だけのログでは、horizon 別 analyze() の本文が main と一致する。"""
    import importlib.util
    dest = Path(f"/tmp/analyze_predlog_main_{MAIN_SHA[:8]}.py")
    if not dest.exists() or dest.stat().st_size == 0:
        try:
            dest.write_bytes(subprocess.check_output(
                ["git", "show", f"{MAIN_SHA}:analyze_predlog.py"], cwd=BRANCH, stderr=subprocess.PIPE,
            ))
        except subprocess.CalledProcessError as exc:
            pytest.skip(
                f"{MAIN_SHA}:analyze_predlog.py を git show できない。"
                "浅い clone では機能 PR より前のコミットが無い。"
                f" {exc.stderr.decode('utf-8', 'replace')[:200]}"
            )
    spec = importlib.util.spec_from_file_location("verify_main_analyze", dest)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    with (BRANCH / "docs" / "predictions_log.csv").open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and {r.get("strategy_tag") for r in rows} == {"llm_catalyst"}

    def dump(mod, subset, label):
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.analyze(subset, label)
        return buf.getvalue()

    for horizon in ("1d", "3d"):
        subset = [r for r in rows if r.get("horizon") == horizon]
        left = dump(az, subset, f"horizon = {horizon}")
        right = dump(base, subset, f"horizon = {horizon}")
        assert left == right, horizon


def test_duplicate_pred_id_keeps_first_and_warns(tmp_path):
    """(strategy_tag, pred_id) は先頭だけ。CSV は書き換えない。n は重複排除後。"""
    rows = []
    # 同一キーを3行。先頭の net だけが集計に残る。
    for tag, pid, first, later in (
        ("llm_catalyst", "2026-07-16-AAA-1d", "+1.00", "+99.00"),
        ("grok_catalyst", "2026-07-16-AAA-1d", "+3.00", "+99.00"),
    ):
        for i, net in enumerate((first, later, later)):
            rows.append(_row(
                pred_id=pid, session_date="2026-07-16", ticker="AAA", strategy_tag=tag,
                direction="up", lean="up", horizon="1d", net_return_pct=net,
                return_pct=net, raw_return_pct="+1.00",
            ))
    # 空 pred_id は仕様のキーに含まれるが、別テストで観察する。ここは非空だけ。
    path = tmp_path / "dup.csv"
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    before = path.read_bytes()
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(path)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    after = path.read_bytes()
    text = proc.stdout + proc.stderr
    assert after == before, "CSV が書き換えられた"
    kept, dropped = az.dedupe_rows(rows)
    assert dropped == 4
    assert [r["net_return_pct"] for r in kept if r["strategy_tag"] == "llm_catalyst"] == ["+1.00"]
    assert [r["net_return_pct"] for r in kept if r["strategy_tag"] == "grok_catalyst"] == ["+3.00"]
    assert "重複行を除外: 4 件" in text
    # 各アーム 1 トレード。3倍の 6 にはならない。先頭行の +1 と +3 が残る。
    assert "トレード単位 (n=6)" not in text
    assert "トレード単位 (n=3)" not in text
    llm = text.split("strategy_tag = llm_catalyst", 1)[1].split("strategy_tag = ", 1)[0]
    grok = text.split("strategy_tag = grok_catalyst", 1)[1]
    assert "トレード単位 (n=1)" in llm
    assert "トレード単位 (n=1)" in grok
    assert "+1.000%" in llm
    assert "+99.000%" not in llm
    assert "+3.000%" in grok


def test_tstat_unchanged_and_display_hides_tiny_sd():
    assert az.tstat([2.0, 2.0, 2.0]) == 0.0
    assert az.tstat([2.0]) == 0.0
    assert az.tstat([]) == 0.0
    near = [1.0, 1.0 + 1e-15, 1.0 - 1e-15]
    assert statistics.stdev(near) < 1e-12
    # tstat 自体は P0 契約のまま。近零分散で巨大値でも None にはしない。
    raw = az.tstat(near)
    sd = statistics.stdev(near)
    expected = statistics.mean(near) / (sd / math.sqrt(len(near)))
    assert abs(expected) > 1e12
    assert raw == pytest.approx(expected)

    found = None
    normal = [1.0, 2.0, 4.0]
    for name in dir(az):
        if name == "tstat":
            continue
        fn = getattr(az, name)
        if not callable(fn):
            continue
        try:
            low = fn(near)
            high = fn(normal)
        except Exception:
            continue
        if low is None and isinstance(high, float) and math.isfinite(high):
            found = fn
            break
    assert found is not None, "sd < 1e-12 で None を返す tstat 以外の関数が無い"

    # 各アームの t は普通に計算でき、差だけ sd が極小。
    rows = []
    days = ["2026-07-16", "2026-07-17", "2026-07-20"]
    llm = [1.0, 3.0, 5.0]
    noise = [0.0, 1e-15, -1e-15]
    for i, day in enumerate(days):
        rows.append(_row(
            pred_id=f"{day}-AAA-1d", session_date=day, ticker="AAA",
            strategy_tag="llm_catalyst", net_return_pct=f"{llm[i]:.12f}",
            return_pct=f"{llm[i]:.12f}", raw_return_pct="+2.00", lean="up", direction="up",
        ))
        rows.append(_row(
            pred_id=f"{day}-BBB-1d", session_date=day, ticker="BBB",
            strategy_tag="llm_catalyst", net_return_pct="", direction="flat",
            raw_return_pct="-1.00", lean="down",
        ))
        g = llm[i] + 1.0 + noise[i]
        rows.append(_row(
            pred_id=f"{day}-AAA-1d-grok", session_date=day, ticker="AAA",
            strategy_tag="grok_catalyst", net_return_pct=f"{g:.12f}",
            return_pct=f"{g:.12f}", raw_return_pct="+8.00", lean="up", direction="up",
        ))
        rows.append(_row(
            pred_id=f"{day}-BBB-1d-grok", session_date=day, ticker="BBB",
            strategy_tag="grok_catalyst", net_return_pct="", direction="flat",
            raw_return_pct="-1.00", lean="down",
        ))
    path = _write(rows)
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(path)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    text = proc.stdout
    diff = text.split("アーム差", 1)[1]
    one_d = diff.split("horizon=3d", 1)[0]
    assert "計算不能" in one_d
    assert "t=+0.00" not in one_d and "t=0.00" not in one_d
    assert "e+" not in one_d.lower() and "e-" not in one_d.lower()


def _section4(text: str) -> str:
    body = text.split("■ 4.", 1)[1]
    lines = []
    for line in body.splitlines():
        if line.startswith("■") or line.startswith("===="):
            break
        lines.append(line)
    return "\n".join(lines)


def test_n_below_2_displays_funou_not_zero():
    """n<2 の ■4 は（計算不能）。この表示をそろえる修正はこれから main に入る。"""
    rows = [
        _row(pred_id="2026-07-16-AAA-1d", session_date="2026-07-16", ticker="AAA",
             horizon="1d", net_return_pct="+1.50", return_pct="+1.50", raw_return_pct="+2.00",
             lean="up", direction="up"),
        _row(pred_id="2026-07-16-BBB-1d", session_date="2026-07-16", ticker="BBB",
             horizon="1d", direction="flat", lean="down", raw_return_pct="-1.00",
             net_return_pct=""),
    ]
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(_write(rows))],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    section4 = _section4(proc.stdout)
    line = next(ln for ln in section4.splitlines() if "long-short" in ln)
    assert "（計算不能）" in line
    assert "t=+0.00" not in line


def test_tiny_sd_cross_section_displays_funou():
    """0 でない極小 sd のクロスセクションは計算不能。ちょうど 0 は別テスト。"""
    ups = ["0.001", "0.0010000000000002", "0.0009999999999999", "0.0010000000000001"]
    days = ("2026-07-16", "2026-07-17", "2026-07-20", "2026-07-21")
    rows = []
    for day, up in zip(days, ups):
        rows.append(_row(
            pred_id=f"{day}-U-1d", session_date=day, ticker="U", lean="up", direction="up",
            net_return_pct="+1.00", return_pct="+1.00", raw_return_pct=up,
        ))
        rows.append(_row(
            pred_id=f"{day}-D-1d", session_date=day, ticker="D", lean="down", direction="down",
            net_return_pct="-0.40", return_pct="-0.40", raw_return_pct="0",
        ))
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(_write(rows))],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    section4 = _section4(proc.stdout)
    line = next(ln for ln in section4.splitlines() if "long-short" in ln)
    assert "（計算不能）" in line
    assert "t=+0.00" not in line
    assert "e+" not in line.lower()
