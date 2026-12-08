"""
llm_daily_loop.py — LLM日足ループ（クラウド版・GitHub Actions）

設計:
  * 米国市場の【寄り付き前】(08:30 ET) に実行 → 後知恵バイアス防止
  * 52銘柄すべてにカタリスト駆動の予測を生成（Claude API と、同じ入力の Grok API）
      - lean  : 全銘柄に必ず付ける方向の傾き（クロスセクション検定用）
      - score : 確信度 0-1
      - direction: 実際に賭けるか（up/down/flat）＝選別。閾値未満は flat
  * 1予測 → 2行（horizon=1d / horizon=3d）を出力（別行で記録）
  * 満期の来た行を採点:
      1d … その日の 寄り→引け（賭けた行は stop/target を執行）
      3d … その日の 寄り → 3営業日目の引け
  * 全行の lean を raw_return_pct（方向で符号を変えない生リターン）に記録する
  * コスト: 往復0.5% + 利益のみ25%課税

秘密情報: ANTHROPIC_API_KEY と XAI_API_KEY（環境変数。コードにもログにも書かない）
"""
from __future__ import annotations

import csv, hashlib, json, math, os, sys, datetime as dt
import urllib.error
import urllib.request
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
CLAUDE_STRATEGY = "llm_catalyst"

# Grok アーム。モデル名と reasoning effort は固定。
# Model name `grok-4.7`、reasoning efforts に medium（未指定時の default は high）。
# https://docs.grok.com/developers/models/grok-4.7
# Responses API の指定は reasoning.effort。
# https://docs.grok.com/developers/model-capabilities/text/reasoning
GROK_MODEL = "grok-4.7"
GROK_REASONING_EFFORT = "medium"
GROK_STRATEGY = "grok_catalyst"
XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"
# 公式例の timeout は 3600 秒。ここは呼び出しを打ち切る秒数。時間切れ時に課金されるかは未確認。
GROK_HTTP_TIMEOUT_SEC = 600
# 当月の実請求＋今回見込みがこの額を超えるなら Grok を呼ばない。月が変われば 0 から。
GROK_MONTHLY_CAP_USD = 20.0
# 実請求は usage.cost_in_usd_ticks。1 USD = 10^10 ticks。
# https://docs.grok.com/developers/cost-tracking
TICKS_PER_USD = 10_000_000_000
# 単価 USD / 1M tokens。prompt 200k 未満と以上。キャッシュ割引は見込みに入れない。
# https://docs.grok.com/developers/models/grok-4.7
# Reasoning tokens は completion と同じ単価。
# https://docs.grok.com/developers/pricing
GROK_LONG_CONTEXT_TOKENS = 200_000
GROK_PRICE_INPUT_PER_M = 2.00
GROK_PRICE_OUTPUT_PER_M = 6.00
GROK_PRICE_INPUT_LONG_PER_M = 4.00
GROK_PRICE_OUTPUT_LONG_PER_M = 12.00
# Responses API の max_output_tokens。見える回答だけを制限し、reasoning と
# function call のトークンは数に入らない。
# https://docs.grok.com/developers/model-capabilities/text/best-practices
# Claude の max_tokens=8000 にそろえる。見込みは推論分の課金を見て 16000 のまま。
GROK_MAX_OUTPUT_TOKENS = 8000
GROK_EST_OUTPUT_TOKENS = 16_000

RUNS = os.path.join(HERE, "docs", "arm_runs.csv")
RUN_COLS = [
    "recorded_at_utc", "session_date", "strategy_tag", "status", "reason",
    "cost_in_usd_ticks", "estimated_cost_usd", "estimate_counts",
    "model_requested", "model_returned", "prompt_sha256",
    "started_at_utc", "finished_at_utc", "tools_specified",
    "x_search_calls", "web_search_calls", "citation_count",
    "grok_called_at_utc",
    "grok_truncated",
    "grok_incomplete_reason",
]

# 新規行の direction は、前後空白と大文字小文字だけを揃える。
# long / short / buy などの別名へは対応づけない。
_DIRECTION_VALUES = ("up", "down", "flat")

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


def build_prediction_user_prompt(ctx, session_date, regime_hint=""):
    """Claude と Grok が共有するユーザープロンプト。文面はこの関数だけが作る。"""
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
    return user


def claude_request_kwargs(user_prompt):
    """messages.create に渡す引数。テストがこの辞書を Grok の body と比較する。"""
    return {
        "model": MODEL,
        "max_tokens": 8000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user_prompt}],
    }


def prompt_sha256(user_prompt):
    """両アーム共通。対象バイトは SYSTEM、改行、user_prompt の UTF-8。"""
    blob = (SYSTEM + "\n" + user_prompt).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def parse_llm_json(txt):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        txt = txt[4:] if txt.startswith("json") else txt
    try:
        return json.loads(txt), None
    except json.JSONDecodeError as e:
        print(f"[warn] JSON parse失敗: {e}\n{txt[:400]}")
        return [], e


def predict(ctx, session_date, regime_hint="", client=None, user_prompt=None, captured=None):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if client is None and not key:
        raise RuntimeError("ANTHROPIC_API_KEY が未設定です（GitHub Secrets に登録してください）")
    if client is None:
        from anthropic import Anthropic
        client = Anthropic(api_key=key)
    if user_prompt is None:
        user_prompt = build_prediction_user_prompt(ctx, session_date, regime_hint)
    msg = client.messages.create(**claude_request_kwargs(user_prompt))
    if captured is not None:
        captured["model"] = getattr(msg, "model", "") or ""
    data, _err = parse_llm_json(msg.content[0].text)
    return data


def normalize_new_prediction(p):
    """新規行の lean / score / direction。既存行の読み直しには使わない。

    direction は前後の空白と大文字小文字だけを揃える。別名は up/down/flat にしない。
    揃えた結果が up/down/flat でなければ不正値とし、score は空欄、direction は flat。
    score が nan / inf / 0〜1 の外のときも同じ。
    キーが無い direction は flat のまま、score が妥当なら score は残す（従来の欠測と同じ）。
    lean は up/down 以外を空欄にする既存の処理のまま。
    """
    lean_raw = str(p.get("lean") or "").strip().lower()
    lean = lean_raw if lean_raw in ("up", "down") else ""

    if "direction" not in p:
        direction = "flat"
        direction_invalid = False
    else:
        raw = p.get("direction")
        if raw is None:
            direction = None
            direction_invalid = True
        else:
            direction = str(raw).strip().lower()
            direction_invalid = direction not in _DIRECTION_VALUES

    score_invalid = False
    score_val = parse_score(p.get("score"))
    if score_val is not None and (
        not math.isfinite(score_val) or score_val < 0 or score_val > 1
    ):
        score_val = None
        score_invalid = True

    if direction_invalid or score_invalid:
        direction = "flat"
        score_s, conf = "", 1
    elif score_val is None:
        if direction in ("up", "down"):
            direction = "flat"
        score_s, conf = "", 1
    else:
        if direction in ("up", "down") and score_val < SCORE_THRESHOLD:
            direction = "flat"
        score_s = f"{score_val:.2f}"
        conf = 3 if score_val >= 0.75 else (2 if score_val >= SCORE_THRESHOLD else 1)
    return {
        "lean": lean,
        "score": score_s,
        "direction": direction,
        "confidence": conf,
        "catalyst_type": p.get("catalyst_type", ""),
        "thesis": str(p.get("thesis", ""))[:300],
    }


def prediction_identity(strategy_tag, session, ticker, horizon):
    return (strategy_tag, session, ticker, horizon)


def claude_pred_id(session, ticker, horizon):
    return f"{session}-{ticker}-{horizon}"


def grok_pred_id(session, ticker, horizon):
    return f"{session}-{ticker}-{horizon}-{GROK_STRATEGY}"


def _prediction_element_ok(p):
    """Grok の事前検証。例外は不正。文字列の ticker 以外は不正。

    文字列 ticker が ctx に無いだけは不正にしない。共通処理が従来どおり飛ばす。
    """
    try:
        if not isinstance(p, dict):
            return False
        if not isinstance(p.get("ticker"), str):
            return False
        for key in ("lean", "direction", "catalyst_type", "thesis"):
            if key in p and p[key] is not None and not isinstance(p[key], str):
                return False
        if "score" in p and p["score"] is not None:
            score = p["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float, str)):
                return False
        return True
    except Exception:
        return False


def grok_predictions_ok(preds):
    """Grok 専用。1件でも不正なら False。共通の行作成の前にだけ使う。"""
    if not isinstance(preds, list):
        return False
    try:
        return all(_prediction_element_ok(p) for p in preds)
    except Exception:
        return False


def append_arm_rows(rows, seen, seen_keys, preds, ctx, *, session, now, bucket_of,
                    strategy_tag, model_note, pred_id_for):
    """両アーム共通。予測を 1d / 3d の2行にする。既存の identity があれば足さない。

    dict でない要素と、文字列でない ticker はその要素だけ飛ばす。
    銘柄リストに無い文字列 ticker も飛ばし、件数だけを stdout に出す。
    """
    if not isinstance(preds, list):
        raise TypeError("予測JSONが配列ではない")
    pending = []
    new_ids = []
    new_keys = []
    skipped = 0
    for p in preds:
        if not isinstance(p, dict):
            continue
        t = p.get("ticker")
        if not isinstance(t, str):
            continue
        if t not in ctx:
            skipped += 1
            continue
        fields = normalize_new_prediction(p)
        for h in ("1d", "3d"):
            pid = pred_id_for(session, t, h)
            key = prediction_identity(strategy_tag, session, t, h)
            if pid in seen or key in seen_keys or pid in new_ids or key in new_keys:
                continue
            # 3d は「賭け」から外す（測定用に lean/score は残すが direction=flat）
            row_dir = fields["direction"] if h == "1d" else "flat"
            pending.append({
                "pred_id": pid,
                "predict_date_jst": now.astimezone(JST).strftime("%Y-%m-%d %H:%M"),
                "session_date": session, "market": "US", "ticker": t,
                "corr_bucket": bucket_of.get(t, ""), "strategy_tag": strategy_tag,
                "lean": fields["lean"], "score": fields["score"], "direction": row_dir,
                "entry_ref": "session_open", "target_pct": "+1.2", "stop_pct": "-0.8",
                "horizon": h, "confidence": fields["confidence"],
                "catalyst_type": fields["catalyst_type"], "regime": "",
                "thesis": fields["thesis"], "status": "open",
                "actual_open": "", "actual_close": "", "return_pct": "",
                "net_return_pct": "", "hit": "", "exit_reason": "",
                "notes": f"model={model_note}", "raw_return_pct": "",
            })
            new_ids.append(pid)
            new_keys.append(key)
    rows.extend(pending)
    seen.update(new_ids)
    seen_keys.update(new_keys)
    if skipped:
        print(f"[{strategy_tag}] 銘柄リスト外のticker: {skipped}件を除外")
    return len(pending)


def grok_request_body(user_prompt):
    """Responses API。tools / search_parameters / x_search / web_search は置かない。"""
    return {
        "model": GROK_MODEL,
        "max_output_tokens": GROK_MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": GROK_REASONING_EFFORT},
        "input": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }


def estimate_grok_cost_usd(user_prompt):
    """呼び出し前の見込み。入力文字数をトークン上限とみなし、キャッシュ割引は入れない。"""
    in_tokens = len(SYSTEM) + len(user_prompt)
    if in_tokens >= GROK_LONG_CONTEXT_TOKENS:
        in_price = GROK_PRICE_INPUT_LONG_PER_M
        out_price = GROK_PRICE_OUTPUT_LONG_PER_M
    else:
        in_price = GROK_PRICE_INPUT_PER_M
        out_price = GROK_PRICE_OUTPUT_PER_M
    return (in_tokens * in_price + GROK_EST_OUTPUT_TOKENS * out_price) / 1_000_000


def grok_output_text(body):
    """Responses API の output_text。Chat Completions の content[0].text は見ない。"""
    output = body.get("output") if isinstance(body, dict) else None
    if not isinstance(output, list):
        raise ValueError("Responses API の output が配列ではない")
    texts = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (isinstance(part, dict) and part.get("type") == "output_text"
                    and isinstance(part.get("text"), str)):
                texts.append(part["text"])
    if not texts:
        raise ValueError("output_text が無い")
    return "\n".join(texts)


def xai_api_key():
    """環境変数を1回だけ strip した値。判定と Authorization の両方にこれを使う。"""
    return (os.environ.get("XAI_API_KEY") or "").strip()


class XaiHTTPStatus(Exception):
    """HTTP ステータスだけを持つ。応答本文は持たない。"""

    def __init__(self, status):
        self.status = int(status)
        super().__init__(f"HTTP {self.status}")


def public_failure(exc):
    """ログと実行記録に書いてよい失敗の表示。型名と HTTP ステータスだけ。"""
    if isinstance(exc, XaiHTTPStatus):
        return f"HTTPError HTTP {exc.status}"
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTPError HTTP {exc.code}"
    if isinstance(exc, TimeoutError):
        return "TimeoutError"
    return type(exc).__name__


def default_xai_transport(body, timeout):
    key = xai_api_key()
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        XAI_RESPONSES_URL,
        data=data,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise XaiHTTPStatus(e.code) from None
    return json.loads(raw)


def _usage_dict(body):
    usage = body.get("usage") if isinstance(body, dict) else None
    return usage if isinstance(usage, dict) else {}


def _ticks(usage):
    if not isinstance(usage, dict) or "cost_in_usd_ticks" not in usage:
        return None
    v = usage.get("cost_in_usd_ticks")
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def _detail_count(usage, name):
    if not isinstance(usage, dict):
        return ""
    details = usage.get("server_side_tool_usage_details")
    if not isinstance(details, dict) or name not in details:
        return ""
    v = details.get(name)
    if isinstance(v, bool) or not isinstance(v, int):
        return ""
    return str(v)


# Best practices が切れの理由として名前を挙げているのは max_output_tokens だけ。
# incomplete_details.reason の他の値は、開いた公式ページでは未確認なので空欄にする。
_INCOMPLETE_REASON_ALLOW = frozenset({"max_output_tokens"})
# reason 欄に書いてよい status。想定外は status=unexpected。生の文字列は書かない。
_STATUS_REASON_ALLOW = {
    "incomplete": "status=incomplete",
    "failed": "status=failed",
    "cancelled": "status=cancelled",
    "in_progress": "status=in_progress",
}


def grok_truncation_fields(body):
    """Responses API の切れ。戻り値は (grok_truncated, grok_incomplete_reason)。

    status が無い、または completed / incomplete 以外なら空欄。
    status が incomplete のときだけ true。理由は incomplete_details.reason。
    https://docs.grok.com/developers/rest-api-reference/inference/responses
    https://docs.grok.com/developers/model-capabilities/text/best-practices
    """
    if not isinstance(body, dict) or "status" not in body:
        return "", ""
    status = body.get("status")
    if not isinstance(status, str) or not status.strip():
        return "", ""
    status = status.strip().lower()
    reason = ""
    details = body.get("incomplete_details")
    if isinstance(details, dict):
        raw = details.get("reason")
        if isinstance(raw, str) and raw.strip() in _INCOMPLETE_REASON_ALLOW:
            reason = raw.strip()
    if status == "incomplete":
        return "true", reason
    if status == "completed":
        return "false", ""
    return "", ""


def _citation_count(body):
    if not isinstance(body, dict) or "citations" not in body:
        return ""
    citations = body.get("citations")
    if isinstance(citations, list):
        return str(len(citations))
    return ""


def _iso_utc(moment):
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.timezone.utc)
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CostLedgerError(Exception):
    """費用台帳を信用できない。上限超過として Grok を止める。"""


_RUN_FIELDS_REQUIRED = ("cost_in_usd_ticks", "estimated_cost_usd", "estimate_counts", "started_at_utc")


def read_runs(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = [n.strip() for n in (reader.fieldnames or []) if n and n.strip()]
        if not names or any(req not in names for req in _RUN_FIELDS_REQUIRED):
            raise CostLedgerError("header")
        return list(reader)


def append_runs(new_rows, path):
    if not new_rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = (not os.path.exists(path)) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_COLS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for r in new_rows:
            w.writerow({c: r.get(c, "") for c in RUN_COLS})


def _nonneg_int_token(raw):
    """空は未記録。整数でない、または負なら台帳を信用しない。"""
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("+"):
        text = text[1:]
    if not text.isdigit():
        raise CostLedgerError("not-integer")
    return int(text)


def month_spent_usd(run_rows, month):
    """当月累計。ticks がある行は実請求。ticks が無く estimate_counts=yes の行は見込みを足す。

    読めない値・整数でない ticks・負の値は CostLedgerError。
    ticks が空で見込み額がある行は、started_at_utc が読めなければ CostLedgerError。
    費用も見込みも無い行は、started_at_utc が空でもエラーにしない。
    """
    total = 0.0
    for r in run_rows:
        if not isinstance(r, dict):
            raise CostLedgerError("row")
        ticks = _nonneg_int_token(r.get("cost_in_usd_ticks"))
        started_at = parse_started_at_utc(r.get("started_at_utc"))
        if ticks is not None and started_at is None:
            raise CostLedgerError("started_at")
        est_flag = (r.get("estimate_counts") or "").strip()
        est_raw = (r.get("estimated_cost_usd") or "").strip()
        if est_flag == "yes" and ticks is None:
            try:
                est = float(est_raw) if est_raw else 0.0
            except ValueError:
                raise CostLedgerError("estimate") from None
            if est < 0 or est != est or est == float("inf"):
                raise CostLedgerError("estimate")
        elif est_raw and ticks is None and est_flag not in ("", "no", "yes"):
            raise CostLedgerError("estimate")
        if started_at is None or started_at.strftime("%Y-%m") != month:
            # 当月以外でも、書いてある ticks が壊れていれば台帳全体を信用しない。
            if ticks is None and (r.get("cost_in_usd_ticks") or "").strip():
                raise CostLedgerError("ticks")
            # 見込みがあるのに日付が読めない行は、当月に入るか分からないので台帳エラー。
            # Grok だけがこの例外で止まる。費用も見込みも無い行はここで抜けて止めない。
            if started_at is None and ticks is None and est_flag == "yes" and est_raw:
                raise CostLedgerError("started_at")
            continue
        if ticks is not None:
            total += ticks / TICKS_PER_USD
        elif est_flag == "yes" and est_raw:
            total += float(est_raw)
    return total


def blank_run(session, strategy, status, reason, **extra):
    row = {c: "" for c in RUN_COLS}
    row["session_date"] = session
    row["strategy_tag"] = strategy
    row["status"] = status
    row["reason"] = reason
    row.update(extra)
    return row


def arm_already_logged(rows, session, strategy_tag):
    return any(
        r.get("session_date") == session and r.get("strategy_tag") == strategy_tag
        for r in rows
    )


def grok_status_allows_rows(body):
    """行を作ってよいのは status が completed か、status が無い応答だけ。"""
    if not isinstance(body, dict) or "status" not in body:
        return True
    status = body.get("status")
    return isinstance(status, str) and status.strip() == "completed"


def grok_status_reason(body):
    """拒否した status の固定文言。許可した語だけを使い、生の値は入れない。"""
    status = body.get("status") if isinstance(body, dict) else None
    if isinstance(status, str):
        return _STATUS_REASON_ALLOW.get(status.strip(), "status=unexpected")
    return "status=unexpected"


def parse_started_at_utc(raw):
    """台帳の started_at_utc を1つの datetime にする。先頭末尾の空白とタブは除く。

    検証と当月判定は、この戻り値だけを使う。読めなければ None。
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        parsed = dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != text:
        return None
    return parsed.replace(tzinfo=dt.timezone.utc)


def guard_skip_reason(et, weekday, before_open, already):
    if not weekday:
        return "平日ではない"
    if not is_nyse_session(et.date()):
        return "NYSE休場"
    if not before_open:
        return "寄り付き後"
    if already:
        return "当日足あり"
    return ""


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


def _run_grok_arm(*, allowed, et, session, weekday, before_open, already,
                  claude_existed, grok_existed, ctx, user_prompt, rows, seen,
                  seen_keys, now, bucket_of, clock, xai_transport, run_rows, runs_path):
    """Grok だけを実行する。例外は呼び出し側が握る。Claude の行は触らない。"""
    recorded = _iso_utc(clock())

    def add(status, reason, **extra):
        extra.setdefault("recorded_at_utc", recorded)
        extra.setdefault("tools_specified", "no")
        run_rows.append(blank_run(session, GROK_STRATEGY, status, reason, **extra))
        print(f"[llm_loop] Grokアーム: {status} {reason}".rstrip())

    if not allowed:
        add("skipped", guard_skip_reason(et, weekday, before_open, already), tools_specified="")
        return 0
    if grok_existed:
        add("skipped", "当日の grok_catalyst 行が既にあるため API を呼ばない", tools_specified="")
        return 0
    if claude_existed:
        add("skipped", "同日再実行のため Grok だけを再呼び出ししない", tools_specified="")
        return 0
    if user_prompt is None or ctx is None:
        add("skipped", "共有コンテキストが無いため Grok を呼ばない", tools_specified="")
        return 0

    prompt_hash = prompt_sha256(user_prompt)
    key = xai_api_key()
    if not key:
        add("skipped", "鍵なし", prompt_sha256=prompt_hash, model_requested=GROK_MODEL)
        return 0

    estimate = estimate_grok_cost_usd(user_prompt)
    estimate_s = f"{estimate:.6f}"
    month = recorded[:7]
    try:
        spent = month_spent_usd(read_runs(runs_path), month)
        ledger_bad = False
    except CostLedgerError:
        spent = None
        ledger_bad = True
    if ledger_bad or spent + estimate > GROK_MONTHLY_CAP_USD:
        cap_reason = (
            "費用記録が読めないため上限超過とみなして Grok を止める"
            if ledger_bad else
            f"当月累計 {spent:.4f} USD + 今回見込み {estimate:.4f} USD が "
            f"{GROK_MONTHLY_CAP_USD:.0f} USD を超える"
        )
        add(
            "skipped",
            cap_reason,
            estimated_cost_usd=estimate_s, estimate_counts="no",
            prompt_sha256=prompt_hash, model_requested=GROK_MODEL,
        )
        return 0

    fresh = clock()
    if fresh.tzinfo is None:
        fresh = fresh.replace(tzinfo=dt.timezone.utc)
    fresh_et = fresh.astimezone(ET)
    if fresh_et.date() != et.date() or fresh_et.time() >= dt.time(9, 30):
        add(
            "skipped", "寄り付き後（呼び出し直前の再判定）",
            estimated_cost_usd=estimate_s, estimate_counts="no",
            prompt_sha256=prompt_hash, model_requested=GROK_MODEL,
        )
        return 0

    body = grok_request_body(user_prompt)
    started = _iso_utc(clock())
    try:
        if xai_transport is not None:
            resp = xai_transport(body)
        else:
            resp = default_xai_transport(body, GROK_HTTP_TIMEOUT_SEC)
        finished = _iso_utc(clock())
    except Exception as e:
        finished = _iso_utc(clock())
        if isinstance(e, TimeoutError):
            reason = "時間切れ"
        else:
            reason = public_failure(e)
        add(
            "error", reason,
            estimated_cost_usd=estimate_s, estimate_counts="yes",
            prompt_sha256=prompt_hash, model_requested=GROK_MODEL,
            started_at_utc=started, finished_at_utc=finished,
            grok_called_at_utc=started,
        )
        return 0

    usage = _usage_dict(resp)
    ticks = _ticks(usage)
    truncated, incomplete_reason = grok_truncation_fields(resp)
    if not grok_status_allows_rows(resp):
        add(
            "error", grok_status_reason(resp),
            cost_in_usd_ticks="" if ticks is None else str(ticks),
            estimated_cost_usd=estimate_s,
            estimate_counts="yes" if ticks is None else "no",
            model_requested=GROK_MODEL, model_returned=(
                resp.get("model") if isinstance(resp, dict) and isinstance(resp.get("model"), str) else ""
            ),
            prompt_sha256=prompt_hash,
            started_at_utc=started, finished_at_utc=finished,
            grok_called_at_utc=started,
            grok_truncated=truncated,
            grok_incomplete_reason=incomplete_reason,
            x_search_calls=_detail_count(usage, "x_search_calls"),
            web_search_calls=_detail_count(usage, "web_search_calls"),
            citation_count=_citation_count(resp),
        )
        return 0
    parse_err = None
    preds = []
    try:
        text = grok_output_text(resp)
    except ValueError as e:
        parse_err = str(e)
    else:
        preds, err = parse_llm_json(text)
        if err is not None:
            parse_err = f"JSON parse失敗: {err}"
            preds = []
        elif not isinstance(preds, list):
            parse_err = "予測JSONが配列ではない"
            preds = []

    before = len(rows)
    row_err = None
    if parse_err is None and not grok_predictions_ok(preds):
        row_err = "TypeError"
    elif parse_err is None:
        try:
            append_arm_rows(
                rows, seen, seen_keys, preds, ctx,
                session=session, now=now, bucket_of=bucket_of,
                strategy_tag=GROK_STRATEGY, model_note=GROK_MODEL,
                pred_id_for=grok_pred_id,
            )
        except Exception as e:
            row_err = public_failure(e)
    n_new = len(rows) - before
    reason = parse_err or row_err or ""
    returned = ""
    if isinstance(resp, dict) and isinstance(resp.get("model"), str):
        returned = resp["model"]
    if reason:
        grok_status = "error"
    elif n_new == 0:
        grok_status = "no_rows"
    else:
        grok_status = "ok"
    truncated, incomplete_reason = grok_truncation_fields(resp)
    add(
        grok_status, reason,
        cost_in_usd_ticks="" if ticks is None else str(ticks),
        estimated_cost_usd=estimate_s,
        estimate_counts="yes" if ticks is None else "no",
        model_requested=GROK_MODEL, model_returned=returned,
        prompt_sha256=prompt_hash,
        started_at_utc=started, finished_at_utc=finished,
        grok_called_at_utc=started,
        grok_truncated=truncated,
        grok_incomplete_reason=incomplete_reason,
        x_search_calls=_detail_count(usage, "x_search_calls"),
        web_search_calls=_detail_count(usage, "web_search_calls"),
        citation_count=_citation_count(resp),
    )
    return n_new


def main(now=None, clock=None, anthropic_client=None, xai_transport=None,
         log_path=None, runs_path=None):
    """now はセッション判定の時刻。clock は Grok 直前の再判定と実行記録の時刻。

    anthropic_client は messages.create を持つオブジェクト。
    xai_transport は grok_request_body の辞書を受けて Responses API の辞書を返す。
    どちらも未指定なら本番のクライアントを使う。
    """
    if "--smoke" in sys.argv:
        smoke_test()
        return
    if clock is None:
        def clock():
            return dt.datetime.now(dt.timezone.utc)
    if now is None:
        now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    log_path = log_path or LOG
    runs_path = runs_path or RUNS

    et = now.astimezone(ET)
    session = et.date().isoformat()

    wl = load_watchlist()
    tickers = [t for t, _ in wl]
    daily = fetch_daily(tickers)
    intraday = fetch_intraday(tickers)
    print(f"[llm_loop] 日足取得 {len(daily)}/{len(tickers)} 銘柄 / "
          f"日中足取得 {len(intraday)}/{len(tickers)} 銘柄")

    rows = read_log(log_path)
    seen = {r["pred_id"] for r in rows}
    seen_keys = {
        prediction_identity(r.get("strategy_tag", ""), r.get("session_date", ""),
                            r.get("ticker", ""), r.get("horizon", ""))
        for r in rows
    }

    # ── 採点（先に実行）。未確定の当日足は score_rows 側で除外する ──
    raw_before = sum(1 for r in rows if str(r.get("raw_return_pct", "")).strip())
    n_scored = score_rows(rows, daily, intraday, now_et=et)
    n_raw = sum(1 for r in rows if str(r.get("raw_return_pct", "")).strip()) - raw_before

    # ── 予測（平日 かつ 寄り付き前 かつ 当日足なし かつ NYSE 立会日）──
    # already は prediction_allowed 内で、確定足に絞る前の daily を見る。
    allowed, weekday, before_open, already = prediction_allowed(et, session, daily)
    # このプロセスが始まった時点の行。保存後にフラグを取り直さない。
    claude_existed = arm_already_logged(rows, session, CLAUDE_STRATEGY)
    grok_existed = arm_already_logged(rows, session, GROK_STRATEGY)

    predict_error = None
    run_rows = []
    recorded = _iso_utc(now)
    ctx = None
    user_prompt = None
    n_new = 0
    n_grok = 0
    bucket_of = dict(wl)

    if not allowed:
        reason = guard_skip_reason(et, weekday, before_open, already)
        print(f"[llm_loop] Claudeアームをスキップ: {reason}")
        run_rows.append(blank_run(
            session, CLAUDE_STRATEGY, "skipped", reason, recorded_at_utc=recorded,
        ))
    elif claude_existed:
        reason = "同日の llm_catalyst 行が既にあるため API を呼ばない"
        print(f"[llm_loop] Claudeアームをスキップ: {reason}")
        run_rows.append(blank_run(
            session, CLAUDE_STRATEGY, "skipped", reason, recorded_at_utc=recorded,
        ))
    else:
        started = ""
        captured = {}
        try:
            ctx = build_context(wl, daily)
            user_prompt = build_prediction_user_prompt(ctx, session)
            started = _iso_utc(clock())
            preds = predict(ctx, session, client=anthropic_client, user_prompt=user_prompt,
                            captured=captured)
            finished = _iso_utc(clock())
            n_new = append_arm_rows(
                rows, seen, seen_keys, preds, ctx,
                session=session, now=now, bucket_of=bucket_of,
                strategy_tag=CLAUDE_STRATEGY, model_note=MODEL,
                pred_id_for=claude_pred_id,
            )
            run_rows.append(blank_run(
                session, CLAUDE_STRATEGY, "ok" if n_new else "no_rows", "",
                recorded_at_utc=recorded, model_requested=MODEL,
                model_returned=captured.get("model") or "",
                prompt_sha256=prompt_sha256(user_prompt),
                started_at_utc=started, finished_at_utc=finished,
            ))
        except Exception as e:
            predict_error = e
            finished = _iso_utc(clock())
            message = public_failure(e)
            print(f"[llm_loop] 予測に失敗したため新規行は作りません: {message}")
            run_rows.append(blank_run(
                session, CLAUDE_STRATEGY, "error", message,
                recorded_at_utc=recorded, model_requested=MODEL,
                prompt_sha256=prompt_sha256(user_prompt) if user_prompt is not None else "",
                started_at_utc=started, finished_at_utc=finished,
            ))

    try:
        write_log(rows, log_path)
        try:
            n_grok = _run_grok_arm(
                allowed=allowed, et=et, session=session, weekday=weekday,
                before_open=before_open, already=already,
                claude_existed=claude_existed, grok_existed=grok_existed,
                ctx=ctx, user_prompt=user_prompt, rows=rows, seen=seen,
                seen_keys=seen_keys, now=now, bucket_of=bucket_of, clock=clock,
                xai_transport=xai_transport, run_rows=run_rows, runs_path=runs_path,
            )
        except Exception as e:
            message = public_failure(e)
            print(f"[llm_loop] Grokアーム: error {message}")
            run_rows.append(blank_run(
                session, GROK_STRATEGY, "error", message, recorded_at_utc=_iso_utc(clock()),
            ))
        write_log(rows, log_path)
    finally:
        try:
            append_runs(run_rows, runs_path)
        except Exception as e:
            print(f"[llm_loop] 実行記録を書けませんでした: {type(e).__name__}")

    closed = sum(1 for r in rows if r["status"] == "closed")
    block_reason = prediction_block_reason(et, weekday, before_open, already)
    if block_reason:
        print(f"[llm_loop] 新規予測を見送り: {block_reason}")
    print(f"[llm_loop] session={session} ET={et:%H:%M} weekday={weekday} "
          f"before_open={before_open} already_open={already}")
    print(f"[llm_loop] 新規予測 {n_new} 行 / 今回採点 {n_scored} 行 / "
          f"raw_return_pct 新規 {n_raw} 行 / 累計 {len(rows)} 行 (closed={closed})")
    print(f"[llm_loop] Grok新規 {n_grok} 行")
    if predict_error is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
