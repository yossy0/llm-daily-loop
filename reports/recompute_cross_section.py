"""PR #2 のマスターログから、クロスセクションを自前で再計算する。

pandas / numpy / 標準ライブラリだけを使う。analyze_predlog も llm_daily_loop も import しない。

使い方:
    python reports/recompute_cross_section.py path/to/predictions_log.csv

日次スプレッド = その日の lean=up の raw_return_pct 平均 − lean=down の平均。
t = 平均 / (標本標準偏差 / sqrt(n))。標本標準偏差は ddof=1。
両側 p 値は Student t の正則化不完全ベータ関数。
raw が空欄の行と、lean が up/down でない行は除外する。
その日に up と down の両方が無い日はスプレッドに入れず、件数だけ数える。
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

COST = 0.5
TAX = 0.25


def to_num(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace("+", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def betainc_reg(x: float, a: float, b: float, eps: float = 1e-14, maxit: int = 300) -> float:
    """正則化不完全ベータ I_x(a, b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - betainc_reg(1.0 - x, b, a, eps, maxit)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - math.log(a) - log_beta(a, b))
    am = 1.0
    bm = 1.0
    az = 1.0
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    for m in range(1, maxit + 1):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        am, bm, az, bz = ap, bp, app, bpp
        if abs(bpp) < 1e-300:
            continue
        am /= bpp
        bm /= bpp
        az /= bpp
        bz = 1.0
        if abs(az - am) < eps * abs(az):
            return front * az
    return front * az


def t_two_sided_p(t: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    x = df / (df + t * t)
    return betainc_reg(x, df / 2.0, 0.5)


def t_stat(values: np.ndarray) -> tuple[float, float, float, float]:
    """平均、標本sd、t、両側p。n<2 または sd=0 の t は 0（実装の tstat と同じ扱い）。"""
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    if n < 2:
        return mean, float("nan"), 0.0, float("nan")
    sd = float(values.std(ddof=1))
    if sd == 0.0:
        return mean, sd, 0.0, float("nan")
    t = mean / (sd / math.sqrt(n))
    return mean, sd, t, t_two_sided_p(t, n - 1)


def cost_net(ret: float) -> float:
    a = ret - COST
    return a * (1.0 - TAX) if a > 0 else a


def daily_spreads(frame: pd.DataFrame, value: str = "raw") -> tuple[list[float], list[str], int]:
    spreads: list[float] = []
    days: list[str] = []
    one_sided = 0
    for day, grp in frame.groupby("session_date", sort=True):
        ups = grp.loc[grp["lean"] == "up", value].dropna()
        dns = grp.loc[grp["lean"] == "down", value].dropna()
        if len(ups) == 0 or len(dns) == 0:
            one_sided += 1
            continue
        spreads.append(float(ups.mean() - dns.mean()))
        days.append(str(day))
    return spreads, days, one_sided


def market_means(full: pd.DataFrame, days: list[str]) -> list[float]:
    """スプレッドと同じ日の、数値 raw を持つ全行の平均（市場代理）。"""
    out = []
    for day in days:
        vals = full.loc[(full["session_date"] == day) & full["raw"].notna(), "raw"]
        out.append(float(vals.mean()) if len(vals) else float("nan"))
    return out


def print_spread(label: str, spreads: list[float]) -> None:
    values = np.asarray(spreads, dtype=float)
    n = len(values)
    if n == 0:
        print(f"{label}: n=0")
        return
    mean, sd, t, p = t_stat(values)
    plus = int((values > 0).sum())
    print(
        f"{label}: n={n} mean={mean:.6f} sd={sd:.6f} t={t:.6f} "
        f"plus={plus}/{n} p={p:.6g}"
    )


def four_layers(frame: pd.DataFrame, horizon: str) -> None:
    traded = frame[
        frame["direction"].isin(["up", "down"])
        & frame["net"].notna()
        & frame["ret"].notna()
    ]
    print(f"\n[{horizon}] trades={len(traded)} sessions={traded['session_date'].nunique()}")
    if traded.empty:
        print("  採点済みトレードなし")
        return
    net = traded["net"].to_numpy(dtype=float)
    hit = float((traded["hit"].str.upper() == "TRUE").mean())
    mean, sd, t, p = t_stat(net)
    print(
        f"  L1 n={len(traded)} hit={hit:.4f} net_mean={mean:.4f} "
        f"net_t={t:.4f} plus={(net > 0).sum()}/{len(net)} p={p:.6g}"
    )
    session = traded.groupby("session_date", sort=True)["net"].mean().to_numpy(dtype=float)
    mean, sd, t, p = t_stat(session)
    print(
        f"  L2 n={len(session)} mean={mean:.4f} sd={sd:.4f} t={t:.4f} "
        f"plus={(session > 0).sum()}/{len(session)} p={p:.6g}"
    )
    unsigned = np.where(traded["direction"].to_numpy() == "up", traded["ret"], -traded["ret"])
    always = np.array([cost_net(float(x)) for x in unsigned])
    edge = float(net.mean() - always.mean())
    print(
        f"  L3 alwaysup={float(always.mean()):.4f} system={float(net.mean()):.4f} edge={edge:.4f}"
    )


def main(path: str) -> None:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "raw_return_pct" not in df.columns:
        raise SystemExit("raw_return_pct 列がありません")
    df["raw"] = to_num(df["raw_return_pct"])
    df["ret"] = to_num(df["return_pct"])
    df["net"] = to_num(df["net_return_pct"])
    print(f"rows={len(df)} horizons={sorted(df['horizon'].unique())}")
    for horizon, group in df.groupby("horizon", sort=True):
        blank_raw = int(group["raw"].isna().sum())
        bad_lean = int((~group["lean"].isin(["up", "down"])).sum())
        excluded = int((group["raw"].isna() | ~group["lean"].isin(["up", "down"])).sum())
        use = group[group["raw"].notna() & group["lean"].isin(["up", "down"])].copy()
        spreads, days, one_sided = daily_spreads(use)
        market = market_means(group, days)
        print(
            f"\n== {horizon} rows={len(group)} blank_raw={blank_raw} "
            f"bad_lean={bad_lean} excluded_rows={excluded} usable_rows={len(use)} "
            f"one_sided_days={one_sided}"
        )
        print_spread("  spread", spreads)
        if len(spreads) >= 3 and len(market) == len(spreads):
            corr = float(np.corrcoef(spreads, market)[0, 1])
            print(f"  corr(spread, mean raw)={corr:.6f}")
        no_flat = use[use["direction"] != "flat"]
        flat_spreads, _, flat_one = daily_spreads(no_flat)
        print_spread(f"  spread without flat (one_sided_days={flat_one})", flat_spreads)
        four_layers(group, str(horizon))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python reports/recompute_cross_section.py predictions_log.csv")
    main(sys.argv[1])
