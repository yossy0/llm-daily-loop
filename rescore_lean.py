"""過去ログの raw_return_pct だけを、確定した日足で埋める。

既存列は変更しない。raw_return_pct が既にある行は上書きしない。
lean または score が空の行は採点しない（空欄のまま。up や 0 で埋めない）。
価格が取れない行は空欄のまま残す（推測で埋めない）。
日中足は使わない。16:00 ET 前の当日足は使わない。
週末と NYSE 終日休場は fill_raw_return が除外する。足が無い日は空欄。

使い方:
    python rescore_lean.py
    python rescore_lean.py docs/predictions_log.csv
"""
from __future__ import annotations

import sys
import datetime as dt
from collections import Counter

from llm_daily_loop import (
    LOG, ET, COLS, read_log, write_log, fetch_daily_range, fill_raw_returns,
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv[0] if argv else LOG
    rows = read_log(path)
    if not rows:
        print(f"[rescore] 行がありません: {path}")
        return 0

    snapshot = [{c: r.get(c, "") for c in COLS if c != "raw_return_pct"} for r in rows]
    tickers = sorted({r.get("ticker", "") for r in rows if r.get("ticker")})
    dates = []
    for r in rows:
        try:
            dates.append(dt.date.fromisoformat(r.get("session_date", "")))
        except ValueError:
            continue
    if not tickers or not dates:
        print("[rescore] 銘柄または session_date がありません。ファイルは変更しません。")
        return 0

    start = (min(dates) - dt.timedelta(days=10)).isoformat()
    # yfinance の end は排他。3営業日目の引けが入る余裕を見る。
    end = (max(dates) + dt.timedelta(days=21)).isoformat()
    now_et = dt.datetime.now(ET)
    print(f"[rescore] {path}  {len(rows)} 行 / {len(tickers)} 銘柄 / {start} .. {end}")
    print(f"[rescore] 確定判定の基準時刻 {now_et:%Y-%m-%d %H:%M %Z}")
    daily = fetch_daily_range(tickers, start, end)
    print(f"[rescore] 日足取得 {len(daily)}/{len(tickers)}")
    # 数値の代入は fill_raw_return だけ。未確定・週末・終日休場は空欄のまま。
    filled = fill_raw_returns(rows, daily, now_et)

    for before, row in zip(snapshot, rows):
        for key, value in before.items():
            if row.get(key, "") != value:
                raise SystemExit(
                    f"[rescore] 既存列を変更したため書き込みを中止: {row.get('pred_id')} {key}"
                )

    write_log(rows, path)
    blank_rows = [r for r in rows if not str(r.get("raw_return_pct", "")).strip()]
    by_ticker = Counter(r.get("ticker", "") for r in blank_rows)
    print(f"[rescore] raw_return_pct を新規に埋めた行: {filled}")
    print(f"[rescore] 空欄のまま: {len(blank_rows)} / 全 {len(rows)}")
    if by_ticker:
        top = ", ".join(f"{t}:{n}" for t, n in by_ticker.most_common(8))
        print(f"[rescore] 空欄の多い銘柄: {top}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
