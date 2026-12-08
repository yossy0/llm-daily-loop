"""既存 predictions_log を main とこの HEAD の採点関数にかけ、全行を比較する。

CSV 自体は書き換えない。価格は両側で同じ合成足。ネットワークは使わない。
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))
CODE = Path(os.environ["VERIFY_CODE_ROOT"]).resolve() if os.environ.get("VERIFY_CODE_ROOT") else BRANCH
LOG = BRANCH / "docs" / "predictions_log.csv"
MAIN_SHA = os.environ.get("VERIFY_MAIN_SHA", "1ce4e51da177b0c7b989274094ecadb97bf38319")
PRE_FIX = "51d0542f5a6ee62b9660927d338a351e271931cf"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git_show(sha: str, path: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", "show", f"{sha}:{path}"], cwd=BRANCH, stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        pytest.skip(
            f"{sha}:{path} を git show できない。"
            "浅い clone では機能 PR より前のコミットが無い。"
            f" {exc.stderr.decode('utf-8', 'replace')[:200]}"
        )


def _main_source() -> Path:
    dest = Path(f"/tmp/llm_daily_loop_main_{MAIN_SHA[:8]}.py")
    if not dest.exists() or dest.stat().st_size == 0:
        dest.write_bytes(_git_show(MAIN_SHA, "llm_daily_loop.py"))
    return dest


def _blank_scores(rows):
    cleared = []
    for src in rows:
        row = copy.deepcopy(src)
        row["status"] = "open"
        for col in (
            "actual_open", "actual_close", "return_pct", "net_return_pct",
            "hit", "exit_reason", "raw_return_pct",
        ):
            row[col] = ""
        cleared.append(row)
    return cleared


def _prices(rows):
    by_ticker: dict[str, set[dt.date]] = {}
    for row in rows:
        try:
            day = dt.date.fromisoformat(row["session_date"])
        except ValueError:
            continue
        by_ticker.setdefault(row["ticker"], set()).add(day)
    frames = {}
    for ticker, days in by_ticker.items():
        ordered = sorted(days)
        # 3d の出口が配列内に残るよう、最終日の翌2営業日を足す。
        extra = ordered[-1]
        added = 0
        while added < 2:
            extra += dt.timedelta(days=1)
            if extra.weekday() < 5:
                ordered.append(extra)
                added += 1
        close = [50.0 + i * 0.37 for i in range(len(ordered))]
        open_ = [c * 0.997 for c in close]
        frames[ticker] = pd.DataFrame(
            {"Open": open_, "High": [c * 1.01 for c in close], "Low": [c * 0.99 for c in close], "Close": close},
            index=ordered,
        )
    return frames


def test_scoring_of_existing_rows_matches_main():
    assert LOG.is_file()
    with LOG.open(newline="", encoding="utf-8-sig") as fh:
        original = list(csv.DictReader(fh))
    assert len(original) == 4382

    head = _load(CODE / "llm_daily_loop.py", "verify_pr5_loop")
    base = _load(_main_source(), "verify_main_loop")
    now = dt.datetime(2026, 12, 8, 16, 0, tzinfo=head.ET)
    frames = _prices(original)

    left = _blank_scores(original)
    right = _blank_scores(original)
    head.score_rows(left, frames, {}, now_et=now)
    base.score_rows(right, frames, {}, now_et=now)

    mismatches = []
    cols = list(original[0].keys())
    for i, (a, b) in enumerate(zip(left, right)):
        for col in cols:
            if a.get(col, "") != b.get(col, ""):
                mismatches.append(
                    f"row={i} pred_id={original[i].get('pred_id')} session={original[i].get('session_date')} "
                    f"ticker={original[i].get('ticker')} horizon={original[i].get('horizon')} "
                    f"col={col} head={a.get(col, '')!r} main={b.get(col, '')!r}"
                )
    # ログに現れる日付の休場判定も並べる。採点結果に出ない差もここに残す。
    dates = sorted({dt.date.fromisoformat(r["session_date"]) for r in original})
    pred_diff = []
    for day in dates:
        h = head.session_bar_confirmed(day, now)
        m = base.session_bar_confirmed(day, now)
        if h != m:
            pred_diff.append(f"{day.isoformat()} head={h} main={m}")
    message = "採点不一致:\n" + "\n".join(mismatches)
    if pred_diff:
        message += "\nsession_bar_confirmed 不一致:\n" + "\n".join(pred_diff)
    assert not mismatches and not pred_diff, message


def test_dec31_scoring_differs_from_51d0542():
    """2027-12-31 と 2032-12-31 は、修正後は closed、51d0542 では open。"""
    head = _load(CODE / "llm_daily_loop.py", "verify_head_dec31")
    pre_path = Path(f"/tmp/llm_daily_loop_{PRE_FIX[:8]}.py")
    if not pre_path.exists() or pre_path.stat().st_size == 0:
        pre_path.write_bytes(_git_show(PRE_FIX, "llm_daily_loop.py"))
    pre = _load(pre_path, "verify_51d0542_loop")
    days = [dt.date(2027, 12, 31), dt.date(2032, 12, 31)]
    now = dt.datetime(2033, 1, 3, 16, 0, tzinfo=head.ET)
    close = [100.0, 110.0]
    open_ = [99.0, 108.0]
    frame = pd.DataFrame({"Open": open_, "Close": close, "High": close, "Low": open_}, index=days)

    def fresh():
        rows = []
        for day in days:
            row = {c: "" for c in head.COLS}
            row.update({
                "pred_id": f"{day.isoformat()}-ZZ-1d",
                "session_date": day.isoformat(),
                "ticker": "ZZ",
                "strategy_tag": "llm_catalyst",
                "lean": "up",
                "score": "0.80",
                "direction": "up",
                "horizon": "1d",
                "status": "open",
                "target_pct": "+1.2",
                "stop_pct": "-0.8",
            })
            rows.append(row)
        return rows

    current, old = fresh(), fresh()
    head.score_rows(current, {"ZZ": frame}, {}, now_et=now)
    pre.score_rows(old, {"ZZ": frame}, {}, now_et=now)
    assert [r["status"] for r in current] == ["closed", "closed"], current
    assert [r["status"] for r in old] == ["open", "open"], old
