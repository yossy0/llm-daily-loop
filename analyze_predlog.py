"""
analyze_predlog.py — 予測ログの厳密分析（horizon別・クラスタ頑健・ベータ分離・クロスセクション）

使い方:
    python analyze_predlog.py predictions_log.csv

4つの階層で評価する（下に行くほど厳しい＝信頼できる）:
  1. トレード単位     … 見かけの成績。同日内の相関を無視するので過大評価になりがち
  2. セッション単位   … 同日の相関を補正。★これが「本当の」サンプル数
  3. ベータ分離       … AlwaysUp(常に買い)と比較。「上げ相場に乗っただけ」を除外
  4. クロスセクション … 同じ日の lean=up 群 vs lean=down 群の raw_return_pct の差。★市場ベータが設計上ゼロ

horizon列（1d / 3d）があれば自動で分けて比較する。
"""
from __future__ import annotations
import csv, sys, math, statistics as st
from collections import defaultdict

COST, TAX = 0.5, 0.25


def num(x):
    try:
        return float(str(x).replace('+', '').strip())
    except (ValueError, AttributeError):
        return None


def cost_net(r):
    a = r - COST
    return a * (1 - TAX) if a > 0 else a


def tstat(v):
    if len(v) < 2:
        return 0.0
    sd = st.stdev(v)
    return st.mean(v) / (sd / math.sqrt(len(v))) if sd else 0.0


# 表示用。tstat() は判定用に 0.0 を返すままにして、こちらは計算できないとき None。
# 標本標準偏差が 1e-12 未満（0 を含む）は、丸め誤差で t が巨大になるため計算しない。
TSTAT_SD_MIN = 1e-12


def tstat_or_none(v):
    """n<2 または sd < 1e-12 のときは None。それ以外は tstat と同じ比。"""
    if len(v) < 2:
        return None
    sd = st.stdev(v)
    if sd < TSTAT_SD_MIN:
        return None
    return st.mean(v) / (sd / math.sqrt(len(v)))


def format_t(v):
    """表示用。計算できない t は空欄ではなく『計算不能』と書く。"""
    t_v = tstat_or_none(v)
    if t_v is None:
        return "（計算不能）"
    return f"{t_v:+.2f}"


def strategy_tag_of(row):
    """集計用の strategy_tag。前後の空白は除く。CSV のセルは書き換えない。"""
    return (row.get("strategy_tag") or "").strip()


def dedupe_rows(rows):
    """同一 (strategy_tag, pred_id) は最初の1行だけ。CSV は書き換えない。

    タグは空白を除いたあとで比べる。pred_id が空の行は同一とみなさない。
    識別子が無い行を1行に潰すと、合成フィクスチャの別観測まで消える。
    """
    seen = set()
    kept = []
    dropped = 0
    for r in rows:
        pid = str(r.get("pred_id") or "").strip()
        if not pid:
            kept.append(r)
            continue
        key = (strategy_tag_of(r), pid)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(r)
    return kept, dropped


def warn_duplicates(dropped):
    if not dropped:
        return
    print(f"⚠ 重複行を除外: {dropped} 件"
          f"（同一 strategy_tag と pred_id は最初の1行だけを集計。CSVは書き換えていない）")


def _print_cross_section(rows):
    print(f"\n■ 4. ★クロスセクション検定（市場ベータを設計上ゼロにする）")
    print("   使用列: raw_return_pct（方向で符号を変えない生リターン。flat を含む）")
    spreads = cross_section_spreads(rows)
    if spreads:
        # n<2 は JS の crossSectionT と同じく計算不能。tstat() は 0.0 のまま。
        # sd がちょうど 0 の t=+0.00 は P0 が見ている。0 より大きく 1e-12 未満だけ計算不能。
        if len(spreads) < 2:
            t_text = format_t(spreads)
        else:
            sd = st.stdev(spreads)
            if 0 < sd < TSTAT_SD_MIN:
                t_text = format_t(spreads)
            else:
                t_text = f"{tstat(spreads):+.2f}"
        print(f"   long-short スプレッド（up群 − down群）: 平均 {st.mean(spreads):+.3f}%"
              f"   t={t_text}  (n={len(spreads)}日)")
        print(f"   プラスの日: {sum(1 for x in spreads if x>0)}/{len(spreads)}")
        print(f"   → 同じ日の中の差なので、相場の上下は相殺されている。"
              f"{'○ 銘柄選択に実力あり' if st.mean(spreads) > 0 else '× 実力を確認できず'}")
    else:
        print("   ⚠ raw_return_pct が揃い、かつ up/down 両方の lean がある日が無く、検定不能")
    return spreads


def analyze(rows, label):
    rows, dropped = dedupe_rows(rows)
    warn_duplicates(dropped)
    tr = [r for r in rows if r.get('direction') in ('up', 'down')
          and num(r.get('net_return_pct')) is not None]
    if not tr:
        # トレード集計は従来どおり出さない（コストモデルも判定基準も変えない）。
        # 3d は途中から direction=flat のみで net_return_pct が空なので、
        # ここで戻るとクロスセクションが一度も計算されない。
        print(f"\n【{label}】 採点済みトレードなし（3d はまだ満期前かもしれません）")
        print("   ⚠ 独立セッションが 0 日しかない。判定には30日以上必要。")
        _print_cross_section(rows)
        return

    net = [num(r['net_return_pct']) for r in tr]
    ret = [num(r['return_pct']) for r in tr]
    hit = [str(r.get('hit', '')).upper() == 'TRUE' for r in tr]

    print("\n" + "=" * 70)
    print(f"【{label}】")
    print("=" * 70)

    # 1) トレード単位
    print(f"■ 1. トレード単位 (n={len(tr)})   ※過大評価になりがち")
    print(f"   方向的中率      : {sum(hit)/len(tr):.1%}    [機械的ベースライン 50.4%]")
    print(f"   コスト後プラス率: {sum(1 for x in net if x>0)/len(net):.1%}")
    print(f"   純益(コスト後)  : 平均 {st.mean(net):+.3f}%   t={format_t(net)}")

    # 2) セッション単位（クラスタ頑健）
    bys = defaultdict(list)
    for r in tr:
        bys[r['session_date']].append(num(r['net_return_pct']))
    sm = [st.mean(v) for _, v in sorted(bys.items())]
    print(f"\n■ 2. ★セッション単位 (n={len(sm)}日)   ※同日の相関を補正した“本当の”標本")
    print(f"   セッション平均の平均: {st.mean(sm):+.3f}%   t={format_t(sm)}   (|t|>2 が目安)")
    print(f"   プラスのセッション  : {sum(1 for x in sm if x>0)}/{len(sm)}")
    if len(sm) < 30:
        print(f"   ⚠ 独立セッションが {len(sm)} 日しかない。判定には30日以上必要。")

    # 3) ベータ分離
    raw = [(num(r['return_pct']) if r['direction'] == 'up' else -num(r['return_pct']))
           for r in tr]
    au = [cost_net(x) for x in raw]
    edge = st.mean(net) - st.mean(au)
    print(f"\n■ 3. ベータ分離（“上げ相場に乗っただけ”を除外）")
    print(f"   AlwaysUp(常に買い) : {st.mean(au):+.3f}%")
    print(f"   このシステム       : {st.mean(net):+.3f}%")
    print(f"   → 付加価値         : {edge:+.3f}%/トレード  "
          f"{'○ シグナルに価値あり' if edge > 0 else '× 価値なし'}")
    dn = [r for r in tr if r['direction'] == 'down']
    if dn:
        dh = [str(r.get('hit', '')).upper() == 'TRUE' for r in dn]
        dnet = [num(r['net_return_pct']) for r in dn]
        print(f"   down予測: {sum(dh)}/{len(dn)} 的中 ({sum(dh)/len(dn):.0%})  "
              f"net {st.mean(dnet):+.3f}%   ← AlwaysUpでは原理的に取れない部分")

    # 4) クロスセクション（市場中立）— 符号を変えない raw_return_pct
    _print_cross_section(rows)


def _group(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return d


def cross_section_spreads(rows):
    """同日の lean=up 群と lean=down 群の raw_return_pct 平均の差。

    raw_return_pct は方向で符号を変えない生リターン。direction が flat の行も含む。
    lean・score・raw_return_pct のいずれかが無い行は除外する。
    """
    usable = []
    for r in rows:
        if r.get("lean") not in ("up", "down"):
            continue
        if num(r.get("score")) is None:
            continue
        if num(r.get("raw_return_pct")) is None:
            continue
        usable.append(r)
    spreads = []
    for _, grp in sorted(_group(usable, "session_date").items()):
        ups = [num(r["raw_return_pct"]) for r in grp if r["lean"] == "up"]
        dns = [num(r["raw_return_pct"]) for r in grp if r["lean"] == "down"]
        if ups and dns:
            spreads.append(st.mean(ups) - st.mean(dns))
    return spreads


def _session_net_means(rows):
    """セッションごとの net_return_pct 平均。analyze のセッション集計と同じ抽出。"""
    bys = defaultdict(list)
    for r in rows:
        if r.get("direction") not in ("up", "down"):
            continue
        v = num(r.get("net_return_pct"))
        if v is None:
            continue
        bys[r["session_date"]].append(v)
    return [st.mean(v) for _, v in sorted(bys.items())]


def _daily_session_mean(rows):
    bys = defaultdict(list)
    for r in rows:
        if r.get("direction") not in ("up", "down"):
            continue
        v = num(r.get("net_return_pct"))
        if v is None:
            continue
        bys[r["session_date"]].append(v)
    return {day: st.mean(v) for day, v in bys.items()}


def _daily_cross_section(rows):
    """日次の long-short スプレッド。cross_section_spreads と同じ定義。"""
    usable = []
    for r in rows:
        if r.get("lean") not in ("up", "down"):
            continue
        if num(r.get("score")) is None:
            continue
        if num(r.get("raw_return_pct")) is None:
            continue
        usable.append(r)
    out = {}
    for day, grp in _group(usable, "session_date").items():
        ups = [num(r["raw_return_pct"]) for r in grp if r["lean"] == "up"]
        dns = [num(r["raw_return_pct"]) for r in grp if r["lean"] == "down"]
        if ups and dns:
            out[day] = st.mean(ups) - st.mean(dns)
    return out


def _fmt_t(values):
    return tstat_or_none(values)


def arm_difference(rows, horizon, left="llm_catalyst", right="grok_catalyst"):
    """同日の (right − left)。戻り値は (セッション差のリスト, クロスセクション差のリスト)。

    集計前に、pred_id がある重複行は最初の1行へ落とす。

    セッション差は、その日の net_return_pct 平均の差。
    クロスセクション差は、その日の up群−down群スプレッドの差。
    両方のアームにその日が無い日は入れない。
    """
    rows, _dropped = dedupe_rows(rows)

    def take(tag):
        return [r for r in rows if strategy_tag_of(r) == tag and r.get("horizon") == horizon]

    left_rows, right_rows = take(left), take(right)
    left_s, right_s = _daily_session_mean(left_rows), _daily_session_mean(right_rows)
    days = sorted(set(left_s) & set(right_s))
    session_diffs = [right_s[d] - left_s[d] for d in days]
    left_c, right_c = _daily_cross_section(left_rows), _daily_cross_section(right_rows)
    cdays = sorted(set(left_c) & set(right_c))
    cross_diffs = [right_c[d] - left_c[d] for d in cdays]
    return session_diffs, cross_diffs


def _print_series(role, horizon, name, values):
    if not values:
        print(f"   [{role}] horizon={horizon}  {name}: 平均 n/a  t={format_t(values)}  (n=0日)")
        return
    t_s = format_t(values)
    print(f"   [{role}] horizon={horizon}  {name}: 平均 {st.mean(values):+.3f}%  t={t_s}  (n={len(values)}日)")


def print_fixed_primary(rows, strategy_tag=None):
    """主検定は 1d のセッションt とクロスセクション。3d は参考。高い方は採らない。"""
    rows, dropped = dedupe_rows(rows)
    warn_duplicates(dropped)
    scope = f"strategy_tag={strategy_tag} " if strategy_tag else ""
    print("\n" + "=" * 70)
    print(f"■ 主検定は {scope}horizon=1d のセッションt とクロスセクションに固定")
    print("  3d は参考値。t値や付加価値の高い方は採用しない。")
    print("  判定の目安（|t|>2、独立30セッション、往復0.5%＋利益25%課税）は変えていない。")
    print("=" * 70)
    for horizon, role in (("1d", "主検定"), ("3d", "参考")):
        sub = [r for r in rows if r.get("horizon") == horizon]
        _print_series(role, horizon, "セッションt", _session_net_means(sub))
        _print_series(role, horizon, "クロスセクションt", cross_section_spreads(sub))


def print_arm_diff(rows):
    rows, dropped = dedupe_rows(rows)
    warn_duplicates(dropped)
    print("\n" + "=" * 70)
    print("■ アーム差（grok_catalyst − llm_catalyst）")
    print("  主検定は horizon=1d の日次差の t。3d は参考。")
    print("=" * 70)
    for horizon, role in (("1d", "主検定"), ("3d", "参考")):
        session_diffs, cross_diffs = arm_difference(rows, horizon)
        _print_series(role, horizon, "セッション平均の差", session_diffs)
        _print_series(role, horizon, "クロスセクション差", cross_diffs)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "predictions_log.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"読込: {path}  ({len(rows)} 行)")
    rows, dropped = dedupe_rows(rows)
    if dropped:
        warn_duplicates(dropped)
    else:
        print("⚠ 重複行を除外: 0 件（同一 strategy_tag と pred_id は最初の1行だけを集計。CSVは書き換えていない）")

    tags = sorted({strategy_tag_of(r) for r in rows})
    horizons = sorted({r.get("horizon", "") for r in rows if r.get("horizon")})
    multi = len(tags) > 1
    groups = tags or [""]

    def subset_for(tag):
        if not multi:
            return rows
        return [r for r in rows if strategy_tag_of(r) == tag]

    def label(horizon, tag):
        base = f"horizon = {horizon}"
        if multi:
            return f"{base} | strategy_tag = {tag}"
        return base

    if len(horizons) > 1:
        for tag in groups:
            subset = subset_for(tag)
            for h in horizons:
                analyze([r for r in subset if r.get("horizon") == h], label(h, tag))
        if multi and {"grok_catalyst", "llm_catalyst"} <= set(tags):
            print_arm_diff(rows)
        if multi:
            for tag in groups:
                print_fixed_primary(subset_for(tag), strategy_tag=tag or None)
        else:
            print_fixed_primary(rows)
    else:
        horizon_name = horizons[0] if horizons else "(単一)"
        for tag in groups:
            analyze(subset_for(tag), label(horizon_name, tag))
        if multi and {"grok_catalyst", "llm_catalyst"} <= set(tags):
            print_arm_diff(rows)


if __name__ == "__main__":
    main()
