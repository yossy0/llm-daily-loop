"""実ログのクロスセクションを、analyze_predlog を使わずに計算し直す。"""
from __future__ import annotations

import csv
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))
CODE = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else BRANCH
LOG = BRANCH / "docs" / "predictions_log.csv"
MAIN_SHA = os.environ.get("VERIFY_MAIN_SHA", "1ce4e51da177b0c7b989274094ecadb97bf38319")

# 先方の提示値。独立計算がこの丸めと違うなら、このテストは FAIL する。
CLAIM = {
    "1d": {"mean": "+0.022%", "t": "+0.17", "n": 43, "plus": 21},
    "3d": {"mean": "-0.396%", "t": "-1.77", "n": 43, "plus": 17},
}


def _num(value):
    try:
        return float(str(value).replace("+", "").strip())
    except (TypeError, ValueError, AttributeError):
        return None


def _t(values):
    if len(values) < 2:
        return 0.0
    sd = statistics.stdev(values)
    if not sd:
        return 0.0
    return statistics.mean(values) / (sd / math.sqrt(len(values)))


def independent_spreads(rows, horizon):
    buckets = defaultdict(lambda: {"up": [], "down": []})
    for row in rows:
        if row.get("horizon") != horizon:
            continue
        if (row.get("strategy_tag") or "") != "llm_catalyst":
            continue
        lean = row.get("lean")
        if lean not in ("up", "down"):
            continue
        score = _num(row.get("score"))
        raw = _num(row.get("raw_return_pct"))
        if score is None or raw is None:
            continue
        buckets[row["session_date"]][lean].append(raw)
    spreads = []
    for day in sorted(buckets):
        ups, downs = buckets[day]["up"], buckets[day]["down"]
        if ups and downs:
            spreads.append(statistics.mean(ups) - statistics.mean(downs))
    return spreads


def _load_rows():
    with LOG.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def test_independent_cross_section_matches_claim_and_main(tmp_path):
    rows = _load_rows()
    assert len(rows) == 4382
    assert {r.get("strategy_tag") for r in rows} == {"llm_catalyst"}
    head = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(LOG)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    assert head.returncode == 0, head.stderr
    main_py = tmp_path / "analyze_main.py"
    try:
        main_py.write_bytes(subprocess.check_output(
            ["git", "show", f"{MAIN_SHA}:analyze_predlog.py"], cwd=BRANCH, stderr=subprocess.PIPE,
        ))
    except subprocess.CalledProcessError as exc:
        pytest.skip(
            f"{MAIN_SHA}:analyze_predlog.py を git show できない。"
            "浅い clone では機能 PR より前のコミットが無い。"
            f" {exc.stderr.decode('utf-8', 'replace')[:200]}"
        )
    # main のスクリプトはリポジトリ直下のモジュールを import しない。単体実行で足りる。
    base = subprocess.run(
        [sys.executable, str(main_py), str(LOG)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert base.returncode == 0, base.stderr

    for horizon, claim in CLAIM.items():
        spreads = independent_spreads(rows, horizon)
        mean_s = f"{statistics.mean(spreads):+.3f}%"
        t_s = f"{_t(spreads):+.2f}"
        plus = sum(1 for x in spreads if x > 0)
        assert (mean_s, t_s, len(spreads), plus) == (
            claim["mean"], claim["t"], claim["n"], claim["plus"],
        ), (horizon, mean_s, t_s, len(spreads), plus, claim)
        needle_mean = f"平均 {claim['mean']}"
        needle_t = f"t={claim['t']}"
        needle_n = f"(n={claim['n']}日)"
        needle_plus = f"{claim['plus']}/{claim['n']}"
        # この horizon のクロスセクション本文に、独立計算と同じ丸めが出る。
        assert needle_mean in head.stdout
        assert needle_t in head.stdout
        assert needle_n in head.stdout
        assert needle_plus in head.stdout
        assert needle_mean in base.stdout and needle_t in base.stdout


def test_triplicated_real_log_keeps_values_and_warns(tmp_path):
    rows = _load_rows()
    src = LOG.read_bytes()
    tripled = tmp_path / "tripled.csv"
    tripled.write_bytes(src)
    # ヘッダを残し、データ行を各3回にする。
    lines = src.splitlines(keepends=True)
    body = lines[1:]
    tripled.write_bytes(lines[0] + b"".join(line * 3 for line in body))
    before = tripled.read_bytes()
    proc = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(tripled)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    assert tripled.read_bytes() == before
    text = proc.stdout
    dropped = 2 * len(rows)
    assert f"{dropped}" in text
    assert any(w in text for w in ("重複", "除外", "⚠"))
    plain = subprocess.run(
        [sys.executable, str(CODE / "analyze_predlog.py"), str(LOG)],
        cwd=BRANCH, capture_output=True, text=True, check=False,
    )
    def interesting(blob):
        kept = []
        for line in blob.splitlines():
            if line.startswith("読込:") or "重複行を除外" in line:
                continue
            kept.append(line)
        return "\n".join(kept)
    assert interesting(text) == interesting(plain.stdout)
