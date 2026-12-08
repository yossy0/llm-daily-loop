"""
llm_daily_loop.py — LLM日足ループ（クラウド版・GitHub Actions）

設計:
  * 米国市場の【寄り付き前】(08:30 ET) に実行 → 後知恵バイアス防止
  * 52銘柄すべてにカタリスト駆動の予測を生成（Claude API）
      - lean  : 全銘柄に必ず付ける方向の傾き（クロスセクション検定用）
      - score : 確信度 0-1
      - direction: 実際に賭けるか（up/down/flat）＝選別。閾値未満は flat
  * 1予測 → 2行（horizon=1d / horizon=3d）を出力（別行で記録）
  * 満期の来た行を採点:
      1d … その日の 寄り→引け（賭けた行は stop/target を執行）
      3d … その日の 寄り → 3営業日目の引け
  * 全行の lean を raw_return_pct（方向で符号を変えない生リターン）に記録する
  * コスト: 往復0.5% + 利益のみ25%課税

秘密情報: ANTHROPIC_API_KEY のみ（環境変数。コードに書かない）
"""
from __future__ import annotations

import csv, json, os, sys, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "docs", "predictions_log.csv")
WATCH = os.path.join(HERE, "watchlist.csv")

ET = ZoneInfo("America/New_York")
JST = ZoneInfo("Asia/Tokyo")

ROUND_TRIP_COST = 0.5      # 往復%
TAX = 0.25                 # 利益のみ課税
SCORE_THRESHOLD = 0.60     # これ未満は flat（見送り）。選別を維持する
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")

COLS = ["pred_id","predict_date_jst","session_date","market","ticker","corr_bucket",
        "strategy_tag","lean","score","direction","entry_ref","target_pct","stop_pct",
        "horizon","confidence","catalyst_type","regime","thesis","status",
        "actual_open","actual_close","return_pct","net_return_pct","hit",
        "exit_reason","notes","raw_return_pct"]


def cost_net(r: float) -> float:
    a = r - ROUND_TRIP_COST
    return a * (1 - TAX) if a > 0 else a


def load_watchlist():
    with open(WATCH, encoding="utf-8-sig") as f:
        return [(r["ticker"], r.get("corr_bucket", "")) for r in csv.DictReader(f)]


def read_log(path=None):
    path = path or LOG
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_log(rows, path=None):
    path = path or LOG
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


# ─────────────────────────── データ ───────────────────────────

def _split_daily(data, tickers, min_rows):
    """yfinance の日足を ticker -> DataFrame（index は市場の日付）に分ける。"""
    out = {}
    if data is None or len(getattr(data, "index", [])) == 0:
        return out
    for t in tickers:
        try:
            df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
            df = df.dropna(subset=["Open", "Close"]).copy()
            df.index = pd.to_datetime(df.index).date
            if len(df) >= min_rows:
                out[t] = df
        except Exception:
            continue
    return out


def fetch_daily(tickers):
    """日足（直近60日）。index は ET の日付。"""
    data = yf.download(tickers, period="60d", interval="1d", progress=False,
                       auto_adjust=False, group_by="ticker", threads=True)
    return _split_daily(data, tickers, min_rows=5)


def fetch_daily_range(tickers, start, end):
    """日足（start 以上、end 未満）。取れない銘柄は結果に含めない。"""
    data = yf.download(tickers, start=start, end=end, interval="1d", progress=False,
                       auto_adjust=False, group_by="ticker", threads=True)
    return _split_daily(data, tickers, min_rows=1)


def fetch_news(ticker, k=4):
    """直近ニュース見出し（無料・キー不要）。取れなければ空。"""
    try:
        items = yf.Ticker(ticker).news or []
        titles = []
        for it in items[:k]:
            c = it.get("content") or it
            ttl = c.get("title") or it.get("title")
            if ttl:
                titles.append(str(ttl)[:160])
        return titles
    except Exception:
        return []


def build_context(tickers_buckets, daily):
    ctx = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        news_map = dict(zip([t for t, _ in tickers_buckets],
                            ex.map(lambda tb: fetch_news(tb[0]), tickers_buckets)))
    for t, bucket in tickers_buckets:
        df = daily.get(t)
        if df is None or len(df) < 21:
            continue
        c = df["Close"]
        ctx[t] = {
            "bucket": bucket,
            "chg_1d": round((c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
            "chg_5d": round((c.iloc[-1] / c.iloc[-6] - 1) * 100, 2),
            "chg_20d": round((c.iloc[-1] / c.iloc[-21] - 1) * 100, 2),
            "last_close": round(float(c.iloc[-1]), 2),
            "news": news_map.get(t, []),
        }
    return ctx


# ─────────────────────────── 予測（Claude API） ───────────────────────────

SYSTEM = """あなたは米国株のデイトレード予測を行う定量アナリストです。

【最重要の前提】
- 価格だけから作るテクニカル指標（移動平均・RSI等）には予測力が無いことが、
  12,492トレードの検証で確認されています（方向的中率50.4%＝コイン投げ）。
  よってテクニカルをシグナルにしないでください。
- あなたの比較優位は「カタリスト（材料）の解釈」です。ニュース・イベント・
  セクター波及・地合いの因果を読んでください。
- 往復0.5%のコストと利益への25%課税があります。値幅が小さい予測は必ず損になります。
  「動く理由がある」銘柄だけを賭けの対象にしてください。

【出力ルール】
各銘柄について必ず次を出力:
- lean: "up" か "down"（必ずどちらか。賭けるかどうかとは無関係な"傾き"）
- score: 0.00〜1.00 の確信度
- direction: 実際に賭けるなら "up"/"down"、見送るなら "flat"
  ※ 明確なカタリストが無い銘柄は迷わず "flat" にしてください。
     見送りは失点ではありません。大半が "flat" で構いません。
- catalyst_type: 材料の種類（例: earnings, oil_supply_shock, guidance_cut, none）
- thesis: 根拠を1〜2文（日本語）

必ず JSON配列のみを出力し、説明文は付けないでください。"""


def predict(ctx, session_date, regime_hint=""):
    from anthropic import Anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY が未設定です（GitHub Secrets に登録してください）")
    client = Anthropic(api_key=key)

    lines = []
    for t, d in ctx.items():
        news = " | ".join(d["news"]) if d["news"] else "(ニュース無し)"
        lines.append(f'{t} [{d["bucket"]}] 終値{d["last_close"]} '
                     f'1d{d["chg_1d"]:+.1f}% 5d{d["chg_5d"]:+.1f}% 20d{d["chg_20d"]:+.1f}% :: {news}')
    user = (f"対象セッション: {session_date}（米国市場・寄り付き前）\n"
            f"{regime_hint}\n\n以下の{len(ctx)}銘柄すべてについて予測してください。\n\n"
            + "\n".join(lines) +
            '\n\n出力形式（JSON配列のみ）:\n'
            '[{"ticker":"NVDA","lean":"up","score":0.72,"direction":"up",'
            '"catalyst_type":"earnings","thesis":"..."}]')

    msg = client.messages.create(model=MODEL, max_tokens=8000,
                                 system=SYSTEM,
                                 messages=[{"role": "user", "content": user}])
    txt = msg.content[0].text.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        txt = txt[4:] if txt.startswith("json") else txt
    try:
        return json.loads(txt)
    except json.JSONDecodeError as e:
        print(f"[warn] JSON parse失敗: {e}\n{txt[:400]}")
        return []


# ─────────────────────────── 採点 ───────────────────────────

def fetch_intraday(tickers):
    """日中足(15分・直近60日)を ticker->DataFrame(indexはET) で返す。
    取得不能な銘柄・失敗時は空にし、採点側で日足引けにフォールバックする（捏造しない）。"""
    try:
        data = yf.download(tickers, period="60d", interval="15m", progress=False,
                           auto_adjust=False, group_by="ticker", threads=True, prepost=False)
    except Exception:
        return {}
    out = {}
    for t in tickers:
        try:
            df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
            df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
            if len(df) == 0:
                continue
            idx = df.index
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            df.index = idx.tz_convert(ET)
            out[t] = df
        except Exception:
            continue
    return out


def managed_exit_1d(intr, session_date, direction, entry, target_pct, stop_pct):
    """1d建玉を当日の日中足で管理決済（stop/target 先着、無ければ引け）。
    戻り値 (ret_pct, exit_price, reason)。ret_pct は方向調整済み（プラス=順行）。
    日中足が無ければ None（採点側で日足引けにフォールバック）。
    同一足で stop/target 両接触は、保守的に stop 優先。"""
    if intr is None:
        return None
    try:
        day = intr[[d.date() == session_date for d in intr.index]]
        day = day.between_time("09:30", "16:00")
    except Exception:
        return None
    if len(day) == 0:
        return None
    tp = abs(target_pct) / 100.0       # 例 +1.2 -> 0.012
    sp = -abs(stop_pct) / 100.0        # 例 -0.8 -> -0.008（必ず負）
    if direction == "up":
        target = entry * (1 + tp)      # 上の利確
        stop = entry * (1 + sp)        # 下の損切り
        for _, b in day.iterrows():
            if float(b["Low"]) <= stop:
                return (sp * 100.0, stop, "stop")
            if float(b["High"]) >= target:
                return (tp * 100.0, target, "target")
    else:                              # down（ショート）
        target = entry * (1 - tp)      # 下の利確
        stop = entry * (1 - sp)        # 上の損切り（sp<0 なので entry より上）
        for _, b in day.iterrows():
            if float(b["High"]) >= stop:
                return (sp * 100.0, stop, "stop")
            if float(b["Low"]) <= target:
                return (tp * 100.0, target, "target")
    # どちらも触れず → 引け
    close = float(day["Close"].iloc[-1])
    raw = (close - entry) / entry * 100.0
    ret = raw if direction == "up" else -raw
    return (ret, close, "引け")


def parse_score(value):
    """数値にできる score だけを返す。空・不正は None（0 で埋めない）。"""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None


def lean_and_score_present(row):
    """クロスセクションに使う行か。欠けた lean / score は補完しない。"""
    if str(row.get("lean", "")).strip() not in ("up", "down"):
        return False
    return parse_score(row.get("score")) is not None


def _nth_weekday(year, month, weekday, n):
    """month の n 回目の weekday（月曜=0）。"""
    first = dt.date(year, month, 1)
    shift = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=shift + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    if month == 12:
        last = dt.date(year + 1, 1, 1) - dt.timedelta(days=1)
    else:
        last = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _easter_sunday(year):
    """グレゴリオ暦の復活祭（日曜）。Good Friday はその2日前。"""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _observed_fixed(year, month, day):
    """土曜は金曜、日曜は月曜にずらした休場日。年をまたいでもそのまま返す。"""
    d = dt.date(year, month, day)
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _new_years_day(year):
    """元日の終日休場。土曜のときは振替を置かない。日曜は月曜。

    NYSE は 1月1日が土曜でも前日金曜（前年12月31日）を閉めない。
    https://www.nyse.com/trade/hours-calendars
    """
    d = dt.date(year, 1, 1)
    if d.weekday() == 5:
        return None
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def nyse_full_holidays(year):
    """NYSE の終日休場。早期引けは含まない（その日の公式終値は使う）。"""
    hol = {
        _nth_weekday(year, 1, 0, 3),       # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),       # Washington's Birthday
        _easter_sunday(year) - dt.timedelta(days=2),
        _last_weekday(year, 5, 0),         # Memorial Day
        _observed_fixed(year, 6, 19),
        _observed_fixed(year, 7, 4),
        _nth_weekday(year, 9, 0, 1),       # Labor Day
        _nth_weekday(year, 11, 3, 4),      # Thanksgiving
        _observed_fixed(year, 12, 25),
    }
    new_year = _new_years_day(year)
    if new_year is not None:
        hol.add(new_year)
    return hol


def is_nyse_session(session_date):
    """週末と NYSE 終日休場は立会日ではない。臨時休場は未収録。"""
    if session_date.weekday() >= 5:
        return False
    years = (session_date.year - 1, session_date.year, session_date.year + 1)
    return session_date not in set().union(*(nyse_full_holidays(y) for y in years))


def prediction_allowed(et, session, daily):
    """新規予測を作るか。

    平日・寄り付き前・当日足なし、に加えて NYSE 終日休場は作らない。
    休場の平日だけを追加で止める。立会日の三条件は元のまま。
    already は確定足で絞る前の daily（取得した足の index）を使う。
    戻り値は (allowed, weekday, before_open, already)。
    """
    weekday = et.weekday() < 5
    before_open = et.time() < dt.time(9, 30)
    already = any(session in [d.isoformat() for d in df.index] for df in daily.values())
    allowed = weekday and before_open and not already and is_nyse_session(et.date())
    return allowed, weekday, before_open, already


def prediction_block_reason(et, weekday, before_open, already):
    """予測を止めた理由。休場の平日だけを返す。それ以外は空（既存ログの形を変えない）。"""
    if weekday and before_open and not already and not is_nyse_session(et.date()):
        return "NYSE休場日"
    return ""


def session_bar_confirmed(session_date, now_et):
    """raw_return_pct に使ってよい足か。

    立会日であり、かつその日の 16:00 ET 以降（過去日を含む）だけ True。
    引け前・週末・終日休場は False。足が無い日は呼び出し側が空欄のまま残す。
    """
    if not is_nyse_session(session_date):
        return False
    if session_date < now_et.date():
        return True
    if session_date > now_et.date():
        return False
    return now_et.time() >= dt.time(16, 0)


def confirmed_history(df, now_et):
    """引け前・週末・終日休場の足を除く。残った Close だけを確定終値として使う。"""
    if df is None or len(df) == 0:
        return df
    keep_idx = [i for i, d in enumerate(df.index) if session_bar_confirmed(d, now_et)]
    return df.iloc[keep_idx]


def horizon_prices(df, session_date, horizon):
    """(寄り, ホライズンの引け, 引けの日付)。その日の足が無ければ None。

    休場日の翌営業日にはずらさない。符号は変えない。日中足は使わない。
    """
    if session_date not in list(df.index):
        return None
    i = list(df.index).index(session_date)
    try:
        entry = float(df["Open"].iloc[i])
    except (TypeError, ValueError, KeyError):
        return None
    if horizon == "1d":
        j = i
    elif horizon == "3d":
        if i + 2 >= len(df):
            return None
        j = i + 2
    else:
        return None
    try:
        exitp = float(df["Close"].iloc[j])
        exit_day = df.index[j]
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if entry == 0 or entry != entry or exitp != exitp:
        return None
    return entry, exitp, exit_day


def fill_raw_return(row, df, now_et):
    """空の raw_return_pct だけを、確定した日足終値から埋める。

    未確定（16:00 ET 前）・週末・NYSE 終日休場、またはその終値が取れないときは
    何も書かない。既存の raw_return_pct と他列は変えない。ここが唯一の数値代入。
    """
    if str(row.get("raw_return_pct", "")).strip():
        return False
    if not lean_and_score_present(row):
        return False
    try:
        sd = dt.date.fromisoformat(row.get("session_date", ""))
    except ValueError:
        return False
    if not session_bar_confirmed(sd, now_et):
        return False
    prices = horizon_prices(confirmed_history(df, now_et), sd, row.get("horizon", ""))
    if prices is None:
        return False
    entry, exitp, exit_day = prices
    if not session_bar_confirmed(exit_day, now_et):
        return False
    row["raw_return_pct"] = f"{(exitp - entry) / entry * 100.0:+.2f}"
    return True


def fill_raw_returns(rows, daily, now_et):
    """確定日足だけで raw_return_pct の空欄を埋める。埋めた行数を返す。"""
    filled = 0
    for row in rows:
        df = daily.get(row.get("ticker"))
        if df is not None and fill_raw_return(row, df, now_et):
            filled += 1
    return filled


def score_rows(rows, daily, intraday, now_et=None):
    """満期の来た open 行を採点。1dは日中足で stop/target を執行（無ければ日足引けにフォールバック）、
    3dは日足の3営業日目引け（従来通り。※新規3dは flat のため実際には対象外）。
    あわせて、lean と score がある行へ raw_return_pct（符号を変えない生リターン）を記録する。
    使う足は 16:00 ET を過ぎた確定足だけ。未確定の当日足では採点しない。
    データが無ければ open のまま、raw_return_pct も空欄のまま（捏造しない）。"""
    if now_et is None:
        now_et = dt.datetime.now(ET)
    confirmed = {}
    for ticker, df in daily.items():
        sub = confirmed_history(df, now_et)
        if sub is not None and len(sub):
            confirmed[ticker] = sub
    scored = 0
    for r in rows:
        df = confirmed.get(r.get("ticker"))
        if df is not None:
            fill_raw_return(r, df, now_et)
        if r.get("status") != "open" or r.get("direction") not in ("up", "down"):
            continue
        if df is None:
            continue
        try:
            sd = dt.date.fromisoformat(r["session_date"])
        except ValueError:
            continue
        idx = [d for d in df.index if d >= sd]
        if not idx or idx[0] != sd:
            continue                      # その日の足がまだ無い
        i = list(df.index).index(sd)
        entry = float(df["Open"].iloc[i])

        if r["horizon"] == "1d":
            try:
                tp = float(str(r.get("target_pct", "")).replace("+", "") or 1.2)
            except (ValueError, TypeError):
                tp = 1.2
            try:
                sp = float(str(r.get("stop_pct", "")).replace("+", "") or -0.8)
            except (ValueError, TypeError):
                sp = -0.8
            res = None
            try:
                res = managed_exit_1d(intraday.get(r["ticker"]), sd,
                                      r["direction"], entry, tp, sp)
            except Exception:
                res = None
            if res is not None:
                ret, exitp, reason = res
            else:                         # フォールバック: 日足の当日引け
                exitp = float(df["Close"].iloc[i])
                raw = (exitp - entry) / entry * 100.0
                ret = raw if r["direction"] == "up" else -raw
                reason = "引け(日足)"
        else:                             # 3d = 3営業日目の引け（従来通り）
            if i + 2 >= len(df):
                continue                  # まだ満期が来ていない
            exitp = float(df["Close"].iloc[i + 2])
            raw = (exitp - entry) / entry * 100.0
            ret = raw if r["direction"] == "up" else -raw
            reason = "3営業日目の引け"

        net = cost_net(ret)
        r["actual_open"] = f"{entry:.2f}"
        r["actual_close"] = f"{exitp:.2f}"
        r["return_pct"] = f"{ret:+.2f}"
        r["net_return_pct"] = f"{net:+.2f}"
        r["hit"] = "TRUE" if ret > 0 else "FALSE"
        r["status"] = "closed"
        r["exit_reason"] = reason + ("(コスト負け)" if (ret > 0 and net < 0) else "")
        scored += 1
    return scored


# ─────────────────────────── メイン ───────────────────────────

def smoke_test():
    """APIキー・モデル名・JSONパースだけを検証する。ログには一切書き込まない。"""
    wl = load_watchlist()[:3]
    tickers = [t for t, _ in wl]
    print(f"[smoke] 対象: {tickers}（書き込みは行いません）")
    daily = fetch_daily(tickers)
    print(f"[smoke] 日足取得: {len(daily)}/{len(tickers)} 銘柄")
    ctx = build_context(wl, daily)
    if not ctx:
        print("[smoke] NG: コンテキストを構築できませんでした")
        sys.exit(1)
    preds = predict(ctx, dt.date.today().isoformat())
    if not preds:
        print("[smoke] NG: 予測が空です（JSONパース失敗の可能性）")
        sys.exit(1)
    print(f"[smoke] OK: Claude API から {len(preds)} 件の予測を取得")
    for p in preds:
        print(f"   {p.get('ticker'):<6} lean={p.get('lean'):<4} score={p.get('score')} "
              f"direction={p.get('direction'):<4} catalyst={p.get('catalyst_type')}")
        print(f"          thesis: {str(p.get('thesis',''))[:90]}")
    print("[smoke] ✓ APIキー・モデル・JSON出力すべて正常。ログは未変更。")


def main():
    if "--smoke" in sys.argv:
        smoke_test()
        return
    now = dt.datetime.now(dt.timezone.utc)
    et = now.astimezone(ET)
    session = et.date().isoformat()

    wl = load_watchlist()
    tickers = [t for t, _ in wl]
    daily = fetch_daily(tickers)
    intraday = fetch_intraday(tickers)
    print(f"[llm_loop] 日足取得 {len(daily)}/{len(tickers)} 銘柄 / "
          f"日中足取得 {len(intraday)}/{len(tickers)} 銘柄")

    rows = read_log()
    seen = {r["pred_id"] for r in rows}

    # ── 採点（先に実行）。未確定の当日足は score_rows 側で除外する ──
    raw_before = sum(1 for r in rows if str(r.get("raw_return_pct", "")).strip())
    n_scored = score_rows(rows, daily, intraday, now_et=et)
    n_raw = sum(1 for r in rows if str(r.get("raw_return_pct", "")).strip()) - raw_before

    # ── 予測（平日 かつ 寄り付き前 かつ 当日足なし かつ NYSE 立会日）──
    n_new = 0
    # already は prediction_allowed 内で、確定足に絞る前の daily を見る。
    allowed, weekday, before_open, already = prediction_allowed(et, session, daily)

    predict_error = None
    try:
        if allowed:
            ctx = build_context(wl, daily)
            try:
                preds = predict(ctx, session)
            except Exception as e:
                # キー値は出さない。採点結果は finally で保存する。
                predict_error = e
                preds = []
                print(f"[llm_loop] 予測に失敗したため新規行は作りません: {type(e).__name__}: {e}")
            if predict_error is None:
                bucket_of = dict(wl)
                for p in preds:
                    t = p.get("ticker")
                    if t not in ctx:
                        continue
                    lean_raw = str(p.get("lean") or "").strip().lower()
                    lean = lean_raw if lean_raw in ("up", "down") else ""
                    score_val = parse_score(p.get("score"))
                    direction = p.get("direction", "flat")
                    if score_val is None:
                        if direction in ("up", "down"):
                            direction = "flat"  # 確信度が無い賭けは作らない
                    elif direction in ("up", "down") and score_val < SCORE_THRESHOLD:
                        direction = "flat"      # 閾値未満は見送り（選別を維持）
                    if score_val is None:
                        score_s, conf = "", 1
                    else:
                        score_s = f"{score_val:.2f}"
                        conf = 3 if score_val >= 0.75 else (2 if score_val >= SCORE_THRESHOLD else 1)
                    for h in ("1d", "3d"):
                        pid = f"{session}-{t}-{h}"
                        if pid in seen:
                            continue
                        # 3d は「賭け」から外す（測定用に lean/score は残すが direction=flat）
                        row_dir = direction if h == "1d" else "flat"
                        rows.append({
                            "pred_id": pid,
                            "predict_date_jst": now.astimezone(JST).strftime("%Y-%m-%d %H:%M"),
                            "session_date": session, "market": "US", "ticker": t,
                            "corr_bucket": bucket_of.get(t, ""), "strategy_tag": "llm_catalyst",
                            "lean": lean, "score": score_s, "direction": row_dir,
                            "entry_ref": "session_open", "target_pct": "+1.2", "stop_pct": "-0.8",
                            "horizon": h, "confidence": conf,
                            "catalyst_type": p.get("catalyst_type", ""), "regime": "",
                            "thesis": str(p.get("thesis", ""))[:300], "status": "open",
                            "actual_open": "", "actual_close": "", "return_pct": "",
                            "net_return_pct": "", "hit": "", "exit_reason": "",
                            "notes": f"model={MODEL}", "raw_return_pct": "",
                        })
                        seen.add(pid)
                        n_new += 1
    finally:
        write_log(rows)

    closed = sum(1 for r in rows if r["status"] == "closed")
    block_reason = prediction_block_reason(et, weekday, before_open, already)
    if block_reason:
        print(f"[llm_loop] 新規予測を見送り: {block_reason}")
    print(f"[llm_loop] session={session} ET={et:%H:%M} weekday={weekday} "
          f"before_open={before_open} already_open={already}")
    print(f"[llm_loop] 新規予測 {n_new} 行 / 今回採点 {n_scored} 行 / "
          f"raw_return_pct 新規 {n_raw} 行 / 累計 {len(rows)} 行 (closed={closed})")
    if predict_error is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
