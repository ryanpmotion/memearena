"""Lab v8 — Regime-Adaptive Meta-Strategy & Higher-Timeframe Alpha Discovery.

Builds directly on Lab v7's massive 208-day finding (130,774 real 1h bars):
  - All 3 old 1h live strategies BLEW UP over 208d (PF 0.50-0.58, 56-63% fee drag!)
  - In BULL: 4h Donchian/KC Breakout scored PF 1.69 (+$11.95), NFI_1h scored PF 1.72!
  - In CHOP: 4h RSI Swing scored PF 1.44 (+$21.15)!
  - In BEAR: 100% CASH beat every long strategy!

Lab v8 tests:
  1. 4h versions of all winning families (cuts turnover ~4x and fee drag <20%!)
  2. Strict SOL regime routing (BULL -> Trend Breakout, CHOP -> 4h Mean-Rev, BEAR -> CASH)
  3. Both DEX costs (0.90% RT + $0.02 gas) AND CEX/limit-order costs (0.30% RT)
  4. Compounding portfolio sim (with max 8% pos / 40% exposure vs 12% / 60% exposure)
  5. Honest 4-fold walk-forward, Ex-Top-2 outliers, and exact capital for $10-$20/day
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from src.research.lab_v7_tournament import (
    Bar,
    build_indicators,
    build_sol_regime_map,
    calc_stats,
    ex_top_k,
    load_history,
    resample_4h,
)

NOTIONAL = 8.0


def sim_costed(
    dataset: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    entry_fn: Callable,
    exit_fn: Callable,
    *,
    swap_fee: float = 0.0025,
    slip: float = 0.0020,
    gas: float = 0.01,
    hard_sl_pct: float = 0.12,
    atr_sl_mult: float | None = None,
    atr_sl_bounds: tuple[float, float] = (0.08, 0.16),
    chandelier_atr: float | None = None,
    trail_activate: float | None = None,
    trail_dist: float = 0.03,
    max_hold: int = 36,
    cooldown: int = 3,
    start_idx: int = 205,
    notional: float = NOTIONAL,
    exit_on_bear: bool = False,
) -> list[dict[str, Any]]:
    def _fee(usd: float) -> float:
        return usd * (swap_fee + slip) + gas

    trades: list[dict[str, Any]] = []
    for sym, bars in dataset.items():
        n = len(bars)
        if n <= start_idx + 20:
            continue
        ts0, ts1 = bars[0].ts, bars[-1].ts
        span = max(ts1 - ts0, 1)
        ind = build_indicators(bars)
        in_pos = False
        e_i = 0
        e_px = 0.0
        peak_px = 0.0
        stop_px = 0.0
        e_fee = 0.0
        cool_until = 0
        e_reg = "CHOP"
        for i in range(start_idx, n - 1):
            b = bars[i]
            reg = sol_regime.get(b.ts) or sol_regime.get((b.ts // 3600) * 3600) or "CHOP"
            if in_pos:
                peak_px = max(peak_px, b.h)
                held = i - e_i
                fold = min(3, int((bars[e_i].ts - ts0) / span * 4))
                if b.l <= stop_px:
                    xp = min(b.o, stop_px)
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _fee(notional * (xp / e_px))
                    trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if fold < 2 else "OOS", "fold": fold,
                        "regime": e_reg, "reason": "SL",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                    continue
                if exit_on_bear and reg == "BEAR":
                    xp = bars[i + 1].o
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _fee(notional * (xp / e_px))
                    trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if fold < 2 else "OOS", "fold": fold,
                        "regime": e_reg, "reason": "BEAR_EXIT",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                    continue
                if trail_activate is not None and (peak_px - e_px) / e_px >= trail_activate:
                    stop_px = max(stop_px, peak_px * (1.0 - trail_dist))
                if chandelier_atr is not None and ind["atr14"][i] > 0:
                    stop_px = max(stop_px, peak_px - chandelier_atr * ind["atr14"][i])
                unreal = (b.c - e_px) / e_px if e_px > 0 else 0.0
                if exit_fn(bars, ind, i, held, unreal) or held >= max_hold:
                    xp = bars[i + 1].o
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _fee(notional * (xp / e_px))
                    trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if fold < 2 else "OOS", "fold": fold,
                        "regime": e_reg, "reason": "EXIT" if held < max_hold else "TIME",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                continue
            if i < cool_until:
                continue
            if entry_fn(bars, ind, i, reg):
                nxt = bars[i + 1]
                if nxt.o <= 0:
                    continue
                e_px = nxt.o
                peak_px = e_px
                if atr_sl_mult is not None and ind["atr14"][i] > 0:
                    lo_b, hi_b = atr_sl_bounds
                    sl_d = max(lo_b, min(hi_b, atr_sl_mult * ind["atr14"][i] / e_px))
                else:
                    sl_d = hard_sl_pct
                stop_px = e_px * (1.0 - sl_d)
                e_fee = _fee(notional)
                e_i = i + 1
                e_reg = reg
                in_pos = True
    return trades


def portfolio_sim(
    trades: list[dict[str, Any]],
    start_eq: float = 100.0,
    pos_pct: float = 0.08,
    max_exp_pct: float = 0.40,
    max_per_sym: int = 1,
    days: float = 208.2,
) -> dict[str, Any]:
    """Chronological compounded portfolio simulation enforcing hard exposure & duplicate caps."""
    ordered = sorted(trades, key=lambda t: t["entry_ts"])
    # Scale each trade's return % by live equity * pos_pct (trades were simulated at NOTIONAL=$8)
    eq = start_eq
    pk = start_eq
    max_dd = 0.0
    active: list[tuple[int, str, float]] = []  # (exit_ts, sym, allocated_usd)
    taken = 0
    for t in ordered:
        ts = t["entry_ts"]
        still: list[tuple[int, str, float]] = []
        for ex_ts, s, pnl_scaled in active:
            if ex_ts <= ts:
                eq += pnl_scaled
                pk = max(pk, eq)
                if pk > 0:
                    max_dd = max(max_dd, (pk - eq) / pk * 100.0)
            else:
                still.append((ex_ts, s, pnl_scaled))
        active = still
        if len(active) >= int(max_exp_pct / pos_pct):
            continue
        if sum(1 for _, s, _ in active if s == t["sym"]) >= max_per_sym:
            continue
        ret_pct = t["net"] / NOTIONAL
        alloc = eq * pos_pct
        active.append((t["exit_ts"], t["sym"], alloc * ret_pct))
        taken += 1

    # Flush remaining
    for _, _, pnl_scaled in sorted(active, key=lambda x: x[0]):
        eq += pnl_scaled
        pk = max(pk, eq)
        if pk > 0:
            max_dd = max(max_dd, (pk - eq) / pk * 100.0)

    total_ret_pct = (eq - start_eq) / start_eq * 100.0
    # Compound daily rate
    daily_cagr = ((eq / start_eq) ** (1.0 / max(days, 1.0)) - 1.0) * 100.0 if eq > 0 else -100.0
    return {
        "taken": taken,
        "end_eq": eq,
        "total_ret_pct": total_ret_pct,
        "daily_pct": daily_cagr,
        "max_dd_pct": max_dd,
        "cap_10d": (10.0 / (daily_cagr / 100.0)) if daily_cagr > 0 else float("inf"),
        "cap_20d": (20.0 / (daily_cagr / 100.0)) if daily_cagr > 0 else float("inf"),
    }


def _print_row(name: str, tr: list[dict[str, Any]], days: float) -> dict[str, Any]:
    st = calc_stats(tr, days)
    ex = calc_stats(ex_top_k(tr, 2), days)
    folds = [calc_stats([t for t in tr if t.get("fold") == f], days / 4)["net"] for f in range(4)]
    pos_folds = sum(1 for x in folds if x > 0)
    print(
        f"| `{name:26s}` | {st['n']:4d} | {st['wr']:4.1f}% | ${st['net']:+6.2f} | {st['pf']:4.2f} | "
        f"{st['drag']:4.1f}% | {st['dd']:4.1f}% | ${ex['net']:+6.2f} ({ex['pf']:4.2f}) | {pos_folds}/4 | {st['pct_day']:+.3f}% |"
    )
    return {"name": name, "st": st, "ex": ex, "folds": folds, "pos_folds": pos_folds}


def main() -> None:
    ds1h = load_history()
    ds4h = {s: resample_4h(bs) for s, bs in ds1h.items()}
    sol_reg = build_sol_regime_map(ds1h["SOL"])
    days = (ds1h["SOL"][-1].ts - ds1h["SOL"][0].ts) / 86400.0

    # --- Define Best 4h & Regime-Gated Candidates ---
    candidates: list[tuple[str, dict[str, list[Bar]], Callable, Callable, dict[str, Any]]] = [
        # A. 4h Trend Breakout (BULL-only vs ALL, plus BEAR exit)
        (
            "DonchKC_4h_BULL_only",
            ds4h,
            lambda bs, ind, i, r: r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
            {"atr_sl_mult": 2.5, "chandelier_atr": 3.0, "max_hold": 60, "exit_on_bear": True},
        ),
        (
            "DonchKC_4h_notBEAR",
            ds4h,
            lambda bs, ind, i, r: r != "BEAR" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
            {"atr_sl_mult": 2.5, "chandelier_atr": 3.0, "max_hold": 60, "exit_on_bear": True},
        ),
        (
            "Donch20_4h_BULL_simple",
            ds4h,
            lambda bs, ind, i, r: r == "BULL" and bs[i].c > ind["ema50"][i] and bs[i].c > ind["donch_hi20"][i],
            lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
            {"atr_sl_mult": 2.5, "chandelier_atr": 3.0, "max_hold": 60, "exit_on_bear": True},
        ),
        (
            "EMA_Pullback_4h_BULL",
            ds4h,
            lambda bs, ind, i, r: r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and bs[i].l <= ind["ema20"][i] * 1.015 and bs[i].c > ind["ema20"][i] and bs[i].c > bs[i].o,
            lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
            {"atr_sl_mult": 2.5, "chandelier_atr": 3.2, "max_hold": 48, "exit_on_bear": True},
        ),
        # B. 4h Mean-Reversion / Swing (CHOP / notBEAR)
        (
            "RSI_Swing_4h_notBEAR",
            ds4h,
            lambda bs, ind, i, r: r != "BEAR" and ind["rsi14"][i - 1] < 38 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.5,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0,
            {"hard_sl_pct": 0.12, "max_hold": 24, "exit_on_bear": True},
        ),
        (
            "RSI_Swing_4h_CHOP_only",
            ds4h,
            lambda bs, ind, i, r: r == "CHOP" and ind["rsi14"][i - 1] < 38 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.5,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0,
            {"hard_sl_pct": 0.12, "max_hold": 24, "exit_on_bear": True},
        ),
        (
            "RSI_Swing_4h_tight35",
            ds4h,
            lambda bs, ind, i, r: r != "BEAR" and ind["rsi14"][i - 1] < 35 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 2.0,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 65.0,
            {"hard_sl_pct": 0.12, "max_hold": 30, "exit_on_bear": True},
        ),
        (
            "BB_Reclaim_4h_notBEAR",
            ds4h,
            lambda bs, ind, i, r: r != "BEAR" and bs[i - 1].c < ind["bb_lo"][i - 1] and bs[i].c > ind["bb_lo"][i] and bs[i].c > bs[i].o and ind["bb_width_pct"][i] >= 8.0,
            lambda bs, ind, i, h, u: bs[i].c >= ind["bb_up"][i],
            {"hard_sl_pct": 0.12, "max_hold": 30, "exit_on_bear": True},
        ),
        (
            "PB_Reclaim_4h_notBEAR",
            ds4h,
            lambda bs, ind, i, r: r != "BEAR" and ind["high24"][i] > 0 and -0.25 <= (bs[i].c - ind["high24"][i]) / ind["high24"][i] <= -0.10 and bs[i].c > bs[i].o and bs[i].c > bs[i - 1].c and bs[i].v >= 0.8 * ind["vol_sma20"][i],
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0,
            {"hard_sl_pct": 0.14, "max_hold": 24, "exit_on_bear": True},
        ),
        # C. 1h Selective BULL-only Dip Reclaims
        (
            "NFI_1h_BULL_only",
            ds1h,
            lambda bs, ind, i, r: r == "BULL" and bs[i].c < ind["ema26"][i] * 0.965 and bs[i].c < ind["bb_lo"][i] and ind["rsi14"][i] < 36 and ind["willr14"][i] < -80 and (ind["ewo"][i] > -10 or ind["ewo"][i] > ind["ewo"][i - 1]) and bs[i].c > bs[i].o,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0 or (bs[i].c >= ind["bb_mid"][i] and u > 0.025),
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.07, 0.14), "trail_activate": 0.04, "trail_dist": 0.03, "max_hold": 48, "cooldown": 6, "exit_on_bear": True},
        ),
        (
            "SMAOffset_EWO_1h_BULL",
            ds1h,
            lambda bs, ind, i, r: r == "BULL" and bs[i].c < ind["sma14"][i] * 0.965 and bs[i].v >= 0.8 * ind["vol_sma20"][i] and ((ind["ewo"][i] > 2.0 and ind["rsi14"][i] < 50) or (ind["ewo"][i] < -8.0 and ind["rsi14"][i] < 30)),
            lambda bs, ind, i, h, u: bs[i].c > ind["sma18"][i] * 1.025,
            {"hard_sl_pct": 0.10, "trail_activate": 0.04, "trail_dist": 0.018, "max_hold": 36, "cooldown": 6, "exit_on_bear": True},
        ),
    ]

    print(f"# Lab v8 — Regime-Adaptive Tournament ({len(ds1h)} assets, {days:.1f}d, DEX 0.90% RT + $0.02 gas)")
    print("| Strategy | N | WR% | Net $ | PF | Drag% | DD% | ExTop2 $ (PF) | Folds | %/day |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    dex_trades: dict[str, list[dict[str, Any]]] = {}
    for name, ds, e_fn, x_fn, kw in candidates:
        tr = sim_costed(ds, sol_reg, e_fn, x_fn, swap_fee=0.0025, slip=0.0020, gas=0.01, **kw)
        dex_trades[name] = tr
        _print_row(name, tr, days)

    print("\n## Same Strategies under CEX / Jupiter-Limit Costs (0.30% RT, $0.00 gas)")
    print("| Strategy | N | WR% | Net $ | PF | Drag% | DD% | ExTop2 $ (PF) | Folds | %/day |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, ds, e_fn, x_fn, kw in candidates:
        tr = sim_costed(ds, sol_reg, e_fn, x_fn, swap_fee=0.0010, slip=0.0005, gas=0.0, **kw)
        _print_row(name, tr, days)

    # --- Compounded Meta-Portfolios (DEX realistic costs) ---
    print("\n## Regime-Adaptive Meta-Portfolio Simulation (DEX 0.90% RT + $0.02 gas)")
    ensembles = {
        "META_A (DonchBULL + RSI4hCHOP)": dex_trades["DonchKC_4h_BULL_only"] + dex_trades["RSI_Swing_4h_CHOP_only"],
        "META_B (DonchBULL + RSI4hnotBEAR)": dex_trades["DonchKC_4h_BULL_only"] + dex_trades["RSI_Swing_4h_notBEAR"],
        "META_C (DonchBULL + NFI1h + RSI4h)": dex_trades["DonchKC_4h_BULL_only"] + dex_trades["NFI_1h_BULL_only"] + dex_trades["RSI_Swing_4h_CHOP_only"],
        "META_D (DonchBULL + EMApb + RSI4h)": dex_trades["DonchKC_4h_BULL_only"] + dex_trades["EMA_Pullback_4h_BULL"] + dex_trades["RSI_Swing_4h_CHOP_only"],
    }
    print("| Ensemble (pos% / maxExp%) | Taken | End Eq ($100) | TotRet% | Daily% | MaxDD% | Cap $10/d | Cap $20/d |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, tr in ensembles.items():
        for pos_p, exp_p in ((0.08, 0.40), (0.12, 0.60)):
            p = portfolio_sim(tr, 100.0, pos_p, exp_p, max_per_sym=1, days=days)
            c10 = f"${p['cap_10d']:,.0f}" if math.isfinite(p["cap_10d"]) else "N/A"
            c20 = f"${p['cap_20d']:,.0f}" if math.isfinite(p["cap_20d"]) else "N/A"
            print(
                f"| `{name} ({int(pos_p*100)}%/{int(exp_p*100)}%)` | {p['taken']:3d} | ${p['end_eq']:6.2f} | "
                f"{p['total_ret_pct']:+6.1f}% | {p['daily_pct']:+.3f}% | {p['max_dd_pct']:4.1f}% | {c10:>9s} | {c20:>9s} |"
            )

    # Save best ensemble summary
    out = {
        "days": days,
        "assets": len(ds1h),
        "dex_summary": {k: calc_stats(v, days) for k, v in dex_trades.items()},
        "meta_dex": {
            k: {
                "8_40": portfolio_sim(v, 100.0, 0.08, 0.40, 1, days),
                "12_60": portfolio_sim(v, 100.0, 0.12, 0.60, 1, days),
            }
            for k, v in ensembles.items()
        },
    }
    Path("data/lab_v8_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
