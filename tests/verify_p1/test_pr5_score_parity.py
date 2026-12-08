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

BRANCH = Path(os.environ.get("VERIFY_BRANCH_ROOT", Path(__file__).resolve().parents[2]))
LOG = BRANCH / "docs" / "predictions_log.csv"
MAIN_SHA = os.environ.get("VERIFY_MAIN_SHA", "1ce4e51da177b0c7b989274094ecadb97bf38319")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _main_source() -> Path:
    dest = Path(f"/tmp/llm_daily_loop_main_{MAIN_SHA[:8]}.py")
    if not dest.exists() or dest.stat().st_size == 0:
        text = subprocess.check_output(["git", "show", f"{MAIN_SHA}:llm_daily_loop.py"], cwd=BRANCH)
        dest.write_bytes(text)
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

    head = _load(BRANCH / "llm_daily_loop.py", "verify_pr5_loop")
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
