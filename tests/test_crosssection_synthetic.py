"""クロスセクション検定の独立検証（合成マスターログ）。

公開入口は ``analyze_predlog.main``（CSV）と ``analyze_predlog.analyze``。
修正後の関数分割は未確定なので、``raw_return_pct`` 列を含むマスターログを渡し、
標準出力のクロスセクション（スプレッド・n・プラス日数・t）を検証する。

期待する定義（修正後）:
    日次スプレッド = mean(lean=up の raw_return_pct) - mean(lean=down の raw_return_pct)
    raw_return_pct は方向で符号を変えない生リターン。
    direction=flat（score<0.60）でも lean があれば採点に入る。
    lean が up/down 以外の行はどちらの群にも入れない。

現行 ``analyze`` は return_pct（方向で符号調整済み）だけを見る。
さらに、net が数値の up/down が 0 件だとセクション4の前に return する。
このファイルの期待値は修正後の定義なので、修正前の main では失敗する。
スキップや xfail にはしない。
"""
from __future__ import annotations

import csv
import io
import contextlib
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_predlog  # noqa: E402

# 表示された t は ``:+.2f``（analyze_predlog.tstat の印刷）。厳密値との許容。
T_PRINT_ABS = 5e-3
SPREAD_ABS = 1e-9
SCORE_FLAT_BELOW = 0.60

MASTER_COLS = [
    "pred_id", "predict_date_jst", "session_date", "market", "ticker",
    "corr_bucket", "strategy_tag", "lean", "score", "direction", "entry_ref",
    "target_pct", "stop_pct", "horizon", "confidence", "catalyst_type",
    "regime", "thesis", "status", "actual_open", "actual_close", "return_pct",
    "net_return_pct", "hit", "exit_reason", "notes", "raw_return_pct",
]

# n>=2 の t は数値。n<2 の ■4 は「（計算不能）」。どちらも同じ行から読む。
_T_TOKEN = r"(?:（計算不能）|[+-]?(?:\d+(?:\.\d+)?|nan|inf))"
_SPREAD_RE = re.compile(
    r"long-short スプレッド.*?平均\s*"
    r"([+-]?(?:\d+(?:\.\d+)?|nan|inf))%"
    rf"\s+t=({_T_TOKEN})"
    r"\s+\(n=(\d+)日\)",
    re.IGNORECASE,
)
_T_UNDEFINED = "（計算不能）"
_PLUS_RE = re.compile(r"プラスの日:\s*(\d+)/(\d+)")


@dataclass
class CrossSection:
    spread: float | None
    t: float | None
    n: int | None
    plus: int | None
    plus_n: int | None
    stdout: str
    n_spread_lines: int
    t_text: str | None = None


def business_days(start: str, n: int) -> list[str]:
    d = date.fromisoformat(start)
    out: list[str] = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:+.2f}"


def _parse_printed_number(token: str) -> float:
    t = token.strip().lower()
    if t in {"nan", "+nan", "-nan"}:
        return float("nan")
    return float(token)


def make_row(
    session_date: str,
    ticker: str,
    lean: str | None,
    direction: str,
    score: float,
    raw_return_pct: float,
    return_pct: float | None,
    *,
    omit_lean: bool = False,
    horizon: str = "1d",
) -> dict:
    """マスターログ1行。return_pct が None のときは空欄（未採点）。"""
    entry = 100.0
    close = entry * (1.0 + raw_return_pct / 100.0)
    if score >= 0.75:
        confidence = "3"
    elif score >= SCORE_FLAT_BELOW:
        confidence = "2"
    else:
        confidence = "1"
    # direction が up/down の行だけ net_return_pct を数値（+0.00）にする。
    # 空のままだと analyze は「採点済みトレードなし」でセクション4の前に return し、
    # クロスセクションの数値が出力されない。ケース1〜3と欠損 lean は、その数値を
    # 見るために早期 return を避けている。+0.00 自体はスプレッド計算に使わない。
    # 全行 flat で net も return_pct も空の経路は
    # test_crosssection_all_flat_raw_only が別に検証する。
    traded = direction in ("up", "down")
    row = {
        "pred_id": f"{session_date}-{ticker}-{horizon}",
        "predict_date_jst": f"{session_date} 08:00",
        "session_date": session_date,
        "market": "US",
        "ticker": ticker,
        "corr_bucket": "synthetic",
        "strategy_tag": "synthetic",
        "lean": "" if lean is None else lean,
        "score": f"{score:.2f}",
        "direction": direction,
        "entry_ref": "session_open",
        "target_pct": "+1.2",
        "stop_pct": "-0.8",
        "horizon": horizon,
        "confidence": confidence,
        "catalyst_type": "synthetic",
        "regime": "",
        "thesis": "synthetic cross-section fixture",
        "status": "closed",
        "actual_open": f"{entry:.2f}",
        "actual_close": f"{close:.2f}",
        "return_pct": _pct(return_pct),
        "net_return_pct": "+0.00" if traded else "",
        "hit": "",
        "exit_reason": "",
        "notes": "synthetic",
        "raw_return_pct": _pct(raw_return_pct),
    }
    if omit_lean:
        row.pop("lean")
    return row


def parse_cross_section(stdout: str) -> CrossSection:
    found = list(_SPREAD_RE.finditer(stdout))
    plus = _PLUS_RE.search(stdout)
    if len(found) != 1:
        return CrossSection(None, None, None, None, None, stdout, len(found))
    m = found[0]
    t_text = m.group(2)
    t_num = None if t_text == _T_UNDEFINED else _parse_printed_number(t_text)
    return CrossSection(
        spread=_parse_printed_number(m.group(1)),
        t=t_num,
        n=int(m.group(3)),
        plus=int(plus.group(1)) if plus else None,
        plus_n=int(plus.group(2)) if plus else None,
        stdout=stdout,
        n_spread_lines=1,
        t_text=t_text,
    )


def evaluate_csv(rows: list[dict]) -> CrossSection:
    """main() と同じく CSV を読んで分析する。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "predictions_log.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MASTER_COLS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in MASTER_COLS})
        argv = sys.argv[:]
        sys.argv = ["analyze_predlog.py", path]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                analyze_predlog.main()
        finally:
            sys.argv = argv
        return parse_cross_section(buf.getvalue())


def evaluate_analyze(rows: list[dict]) -> CrossSection:
    """lean キー自体が無い行を残すため、CSV を介さず analyze を呼ぶ。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze_predlog.analyze(rows, "synthetic")
    return parse_cross_section(buf.getvalue())


def _excerpt(stdout: str) -> str:
    idx = stdout.find("クロスセクション")
    if idx < 0:
        return stdout.strip()
    return stdout[idx - 40:].strip()


def _fmt(result: CrossSection) -> str:
    if result.spread is None and result.n is None:
        return "スプレッド行なし（検定不能または未出力）"
    shown = result.t_text if result.t_text is not None else result.t
    return (
        f"スプレッド={result.spread} n={result.n} "
        f"プラス={result.plus}/{result.plus_n} t={shown}"
    )


def independent_t(values: list[float]) -> float:
    """標本標準偏差（n-1）を使う t。analyze_predlog.tstat は呼ばない。"""
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(var)
    return mean / (sd / math.sqrt(n))


def _problems(
    result: CrossSection,
    *,
    spread: float,
    n: int,
    plus: int,
    t_value: float | None = None,
) -> list[str]:
    problems = []
    if result.n != n:
        problems.append(f"n={result.n}（期待 {n}）")
    if result.plus != plus or result.plus_n != n:
        problems.append(
            f"プラス日={result.plus}/{result.plus_n}（期待 {plus}/{n}）"
        )
    if result.spread is None or abs(result.spread - spread) > SPREAD_ABS:
        problems.append(
            f"スプレッド={result.spread}（期待 {spread:+.4f}、許容 {SPREAD_ABS}）"
        )
    if t_value is not None and (
        result.t is None or abs(result.t - t_value) > T_PRINT_ABS
    ):
        problems.append(
            f"t={result.t}（独立計算 {t_value:.6f}、"
            f"表示が小数2桁のため許容 {T_PRINT_ABS}）"
        )
    # 1日だけのデータは t を数値にしない。spread / n / plus の確認はそのまま。
    if n == 1 and result.t_text != _T_UNDEFINED:
        problems.append(f"t={result.t_text}（n=1 の ■4 は{_T_UNDEFINED}）")
    return problems


def _assert_match(result: CrossSection, detail: str, **expected) -> None:
    problems = _problems(result, **expected)
    message = (
        detail
        + "\n実測: "
        + _fmt(result)
        + "\n--- クロスセクション出力 ---\n"
        + _excerpt(result.stdout)
    )
    assert not problems, "不一致: " + " / ".join(problems) + "\n" + message


def _assert_raw_and_score(rows: list[dict], *, up_raw: float, down_raw: float) -> None:
    for row in rows:
        lean = row.get("lean")
        score = float(row["score"])
        if row["direction"] == "flat":
            assert score < SCORE_FLAT_BELOW
        elif row["direction"] in ("up", "down"):
            assert score >= SCORE_FLAT_BELOW
        if lean == "up":
            assert abs(float(row["raw_return_pct"]) - up_raw) <= SPREAD_ABS
        elif lean == "down":
            assert abs(float(row["raw_return_pct"]) - down_raw) <= SPREAD_ABS


def _directions(rows: list[dict], lean: str) -> set[str]:
    return {row["direction"] for row in rows if row.get("lean") == lean}


# 10営業日。2026-03-02（月）から。
DAYS = business_days("2026-03-02", 10)
# down 群の (a)(c) を置く片側日。この日に up は無く、スプレッド日には入らない。
SIDE_DAY = "2026-03-16"


def _rows_sign_case() -> list[dict]:
    """(b) なし。(a) と (c) だけ。

    生リターンは up群 +1%、down群 −1%。
    direction=down かつ lean=down の行は return_pct=+1、raw_return_pct=−1
    （ショートが下落で利益、という符号調整）。
    """
    rows = []
    for day in DAYS:
        rows.extend([
            # (a) lean と同じ向き
            make_row(day, "UPA", "up", "up", 0.72, +1.0, +1.0),
            make_row(day, "DNA", "down", "down", 0.72, -1.0, +1.0),
            # (c) lean と逆向き
            make_row(day, "UPC", "up", "down", 0.72, +1.0, -1.0),
            make_row(day, "DNC", "down", "up", 0.72, -1.0, -1.0),
        ])
    return rows


def _rows_flat_case() -> list[dict]:
    """(a)(b)(c) を up群・down群の両方に含める。

    10営業日のペアは、down 側が flat だけになるようにしてある。
    flat を除くと down 群が消え、スプレッドを計算できない。
    down の flat は raw_return_pct=−1、return_pct=+1（符号調整済み列）。
    up の flat は raw のみで return_pct は空欄。
    down の (a)(c) は SIDE_DAY にだけ置き、10日の平均を変えない。
    同じ日に置くと flat を除いても raw の平均が +2% のままになり、
    採点漏れを検出できない。
    """
    rows = []
    for day in DAYS:
        rows.extend([
            make_row(day, "UPA", "up", "up", 0.72, +1.0, +1.0),
            make_row(day, "UPC", "up", "down", 0.72, +1.0, -1.0),
            make_row(day, "UPF", "up", "flat", 0.45, +1.0, None),
            make_row(day, "DNF", "down", "flat", 0.45, -1.0, +1.0),
        ])
    rows.extend([
        make_row(SIDE_DAY, "DNA", "down", "down", 0.72, -1.0, +1.0),
        make_row(SIDE_DAY, "DNC", "down", "up", 0.72, -1.0, -1.0),
    ])
    return rows


def _rows_dispersion_case() -> tuple[list[dict], list[float]]:
    """up群は +1% に固定ノイズを足す。down群の生リターンは −1% 一定。

    各日1行ずつ（lean と同じ向き）なので、日次スプレッドは
    ``up_raw - (-1)`` と手で追える。t はこの日次系列から独立に計算する。
    """
    up_raw = [1.0, 1.1, 0.9, 1.2, 0.8, 1.3, 0.7, 1.4, 0.6, 1.5]
    assert len(up_raw) == len(DAYS)
    rows = []
    spreads = []
    for day, raw in zip(DAYS, up_raw):
        rows.append(make_row(day, "UPA", "up", "up", 0.80, raw, raw))
        # 下落 −1% のショート。符号調整後の return_pct は +1。
        rows.append(make_row(day, "DNA", "down", "down", 0.80, -1.0, +1.0))
        spreads.append(raw - (-1.0))
    return rows, spreads


def _rows_priced_neutral() -> list[dict]:
    """return_pct と raw_return_pct が一致する10日。

    direction は両方 up なので、現行実装が return_pct を使っても
    スプレッドは +2% になる。欠損 lean の混入だけを見る。
    """
    rows = []
    for day in DAYS:
        rows.append(make_row(day, "UPA", "up", "up", 0.80, +1.0, +1.0))
        rows.append(make_row(day, "DNA", "down", "up", 0.80, -1.0, -1.0))
    return rows


def test_crosssection_sign_without_flat_rows():
    """(b) を含まない。符号調整済み return_pct だとスプレッドは +2% にならない。"""
    assert len(DAYS) == 10
    assert all(date.fromisoformat(day).weekday() < 5 for day in DAYS)
    rows = _rows_sign_case()
    assert _directions(rows, "up") == {"up", "down"}
    assert _directions(rows, "down") == {"up", "down"}
    assert "flat" not in {row["direction"] for row in rows}
    _assert_raw_and_score(rows, up_raw=1.0, down_raw=-1.0)
    # 符号の取り違えを固定する行: lean=down, direction=down, return=+1, raw=−1
    signed = [
        row for row in rows
        if row["lean"] == "down" and row["direction"] == "down"
    ]
    assert signed
    assert all(row["return_pct"] == "+1.00" and row["raw_return_pct"] == "-1.00"
               for row in signed)

    per_day = [(day, evaluate_csv([r for r in rows if r["session_date"] == day]))
               for day in DAYS]
    summary = evaluate_csv(rows)
    detail = "日別実測:\n" + "\n".join(
        f"  {day}: {_fmt(got)}" for day, got in per_day
    )
    _assert_match(summary, detail, spread=2.0, n=10, plus=10)
    for day, got in per_day:
        _assert_match(got, detail, spread=2.0, n=1, plus=1)


def test_crosssection_flat_rows_required():
    """(b) を含む。flat を除くとスプレッドを計算できない構成。"""
    rows = _rows_flat_case()
    assert _directions(rows, "up") == {"up", "down", "flat"}
    assert _directions(rows, "down") == {"up", "down", "flat"}
    _assert_raw_and_score(rows, up_raw=1.0, down_raw=-1.0)
    assert SIDE_DAY not in DAYS

    without_flat = [row for row in rows if row["direction"] != "flat"]
    dropped = evaluate_csv(without_flat)
    # flat を除いた入力では +2%・10日にならない（現行も修正後も）。
    dropped_ok = dropped.spread is None or abs(dropped.spread - 2.0) > 1e-6 or dropped.n != 10
    assert dropped_ok, (
        "フィクスチャ不良: flat を除いてもスプレッドが +2% のままです\n"
        + _fmt(dropped) + "\n" + _excerpt(dropped.stdout)
    )

    per_day = []
    for day in DAYS:
        day_rows = [row for row in rows if row["session_date"] == day]
        assert {row["direction"] for row in day_rows if row["lean"] == "up"} == {
            "up", "down", "flat"
        }
        assert {row["direction"] for row in day_rows if row["lean"] == "down"} == {"flat"}
        per_day.append((day, evaluate_csv(day_rows)))
    summary = evaluate_csv(rows)
    detail = (
        "flat除外時: " + _fmt(dropped) + "\n"
        + _excerpt(dropped.stdout)
        + "\n日別実測:\n"
        + "\n".join(f"  {day}: {_fmt(got)}" for day, got in per_day)
    )
    _assert_match(summary, detail, spread=2.0, n=10, plus=10)
    for day, got in per_day:
        _assert_match(got, detail, spread=2.0, n=1, plus=1)


def test_crosssection_tstat_with_known_dispersion():
    """ばらつきのある日次スプレッド。期待 t はテスト内で独立に計算する。"""
    rows, spreads = _rows_dispersion_case()
    assert len(spreads) == 10
    assert all(s > 0 for s in spreads)
    expected_t = independent_t(spreads)
    expected_mean = sum(spreads) / len(spreads)

    per_day = []
    for day, spread in zip(DAYS, spreads):
        got = evaluate_csv([row for row in rows if row["session_date"] == day])
        per_day.append((day, got, spread))
    summary = evaluate_csv(rows)
    detail = (
        f"独立計算: 平均スプレッド={expected_mean:.6f} t={expected_t:.6f}\n"
        "日次スプレッド（raw）: "
        + ", ".join(f"{s:.1f}" for s in spreads)
        + "\n日別実測:\n"
        + "\n".join(f"  {day}: {_fmt(got)} 期待={exp}" for day, got, exp in per_day)
    )
    _assert_match(
        summary, detail, spread=expected_mean, n=10, plus=10, t_value=expected_t,
    )
    for day, got, exp in per_day:
        _assert_match(got, detail, spread=exp, n=1, plus=1)


def _rows_all_flat_raw_only() -> list[dict]:
    """全行 direction=flat。return_pct と net_return_pct は空。raw だけ埋める。

    本番の 3d 行は direction=flat のまま return_pct も net も空欄になる。
    horizon は 3d。score は 0.60 未満。
    """
    rows = []
    for day in DAYS:
        for ticker, lean, raw in (("UPF", "up", 1.0), ("DNF", "down", -1.0)):
            row = make_row(
                day, ticker, lean, "flat", 0.45, raw, None, horizon="3d",
            )
            row["status"] = "open"
            row["actual_open"] = ""
            row["actual_close"] = ""
            row["return_pct"] = ""
            row["net_return_pct"] = ""
            row["hit"] = ""
            row["exit_reason"] = ""
            rows.append(row)
    return rows


def test_crosssection_all_flat_raw_only():
    """全行 flat でも raw_return_pct からスプレッド +2% が出ること。

    analyze_predlog.main を通す。net が数値の up/down が無いので、
    現行はセクション4の前に return し、クロスセクション行は出ない。
    """
    rows = _rows_all_flat_raw_only()
    assert {row["session_date"] for row in rows} == set(DAYS)
    assert {row["direction"] for row in rows} == {"flat"}
    assert all(row["return_pct"] == "" for row in rows)
    assert all(row["net_return_pct"] == "" for row in rows)
    assert all(row["raw_return_pct"] for row in rows)
    assert all(row["horizon"] == "3d" for row in rows)
    assert all(float(row["score"]) < SCORE_FLAT_BELOW for row in rows)
    _assert_raw_and_score(rows, up_raw=1.0, down_raw=-1.0)
    for day in DAYS:
        leans = {row["lean"] for row in rows if row["session_date"] == day}
        assert leans == {"up", "down"}

    summary = evaluate_csv(rows)
    detail = (
        "全行 direction=flat、return_pct と net_return_pct は空欄、"
        "raw_return_pct のみ。入口は analyze_predlog.main。"
    )
    _assert_match(summary, detail, spread=2.0, n=10, plus=10)


def test_missing_lean_is_not_scored_as_up():
    """欠損 lean を up 群に混ぜない退行防止。修正前の analyze でも PASS する。

    混ぜると +50% の行でスプレッドが +2% からずれる。
    生成側が欠損 lean を \"up\"、欠損 score を 0 にする処理
    （llm_daily_loop.py の予測書き込み）は対象外。実行しない。
    分析入力に空欄・キー無しが残ったときに採点対象外であることを見る。
    """
    base = _rows_priced_neutral()
    _assert_raw_and_score(base, up_raw=1.0, down_raw=-1.0)

    blank = []
    absent = []
    for day in DAYS:
        poison_blank = make_row(day, "BLK", "", "up", 0.95, +50.0, +50.0)
        assert poison_blank["lean"] == ""
        blank.append(poison_blank)
        poison_absent = make_row(
            day, "ABS", None, "up", 0.95, +50.0, +50.0, omit_lean=True,
        )
        assert "lean" not in poison_absent
        absent.append(poison_absent)

    via_csv = evaluate_csv(base + blank)
    via_analyze = evaluate_analyze(base + blank + absent)
    detail = "CSV（lean 空欄）と analyze 直呼び（空欄とキー無し）"
    _assert_match(via_csv, detail, spread=2.0, n=10, plus=10)
    _assert_match(via_analyze, detail, spread=2.0, n=10, plus=10)
