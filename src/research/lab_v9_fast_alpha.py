"""Lab v9 — Aggressive Short-Term (5-7 Day) Alpha & Risk-Learning Research Lab.

Tests higher-risk, faster-turnover ideas on the 208.25-day, 27-asset dataset (130,774 1h bars):
  1. Cross-sectional Momentum Rotation (top-K strongest coins over 24h/48h/72h, rotated every 12h/24h/48h)
  2. Bear-regime SHORT strategies (turning the 34% dead BEAR regime into active return windows!)
  3. High-beta Volume-Expansion Breakout + trailing ATR stop (cut losers fast, ride runners)
  4. Fast 1h/4h RSI Crash-Bounce / Capitulation Snipers (higher sizing, short holds)
  5. Concentrated sizing (2x25%, 3x20%) & Perp Leverage (1x / 2x / 3x) with liquidation check
  6. Rolling 7-day return distribution (what actually happens in a 5-7 day window!)

Saves JSON summary to data/lab_v9_results.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.research.lab_v7_tournament import (
    Bar,
    build_indicators,
    build_sol_regime_map,
    calc_stats,
    ex_top_k,
    load_history,
    resample_4h,
)

OUT_PATH = Path("data/lab_v9_results.json")


def _rolling_7d_stats(equity_curve: list[tuple[int, float]]) -> dict[str, Any]:
    """Compute rolling 7-day (168h) return distribution across the simulation."""
    if len(equity_curve) < 170:
        return {}
    rets: list[float] = []
    # Step every 24h for overlapping but readable weekly windows
    step = 24
    j = 0
    for i in range(0, len(equity_curve), step):
        t0, e0 = equity_curve[i]
        if e0 <= 1e-6:
            break
        target_t = t0 + 7 * 86400
        while j < len(equity_curve) and equity_curve[j][0] < target_t:
            j += 1
        if j >= len(equity_curve):
            break
        _, e1 = equity_curve[j]
        rets.append((e1 / e0 - 1.0) * 100.0)
    if not rets:
        return {}
    s = sorted(rets)
    n = len(s)
    return {
        "windows": n,
        "median_7d_pct": round(s[n // 2], 2),
        "p90_7d_pct": round(s[int(0.9 * (n - 1))], 2),
        "best_7d_pct": round(s[-1], 2),
        "worst_7d_pct": round(s[0], 2),
        "pct_pos": round(100.0 * sum(1 for x in rets if x > 0) / n, 1),
        "pct_ge_5": round(100.0 * sum(1 for x in rets if x >= 5.0) / n, 1),
        "pct_ge_10": round(100.0 * sum(1 for x in rets if x >= 10.0) / n, 1),
        "pct_le_m10": round(100.0 * sum(1 for x in rets if x <= -10.0) / n, 1),
    }


def sim_xs_rotation(
    data_1h: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    *,
    lookback_h: int = 48,
    rebalance_h: int = 24,
    top_k: int = 2,
    direction: str = "LONG_BULL",  # LONG_BULL, LONG_NOTBEAR, SHORT_BEAR, LONG_SHORT
    fee_rt: float = 0.0030,
    leverage: float = 1.0,
    exposure_pct: float = 0.80,
) -> dict[str, Any]:
    """Cross-sectional momentum rotation on synchronized 1h grid."""
    # Build timestamp -> close map per asset
    px_map: dict[str, dict[int, float]] = {
        s: {b.ts: b.c for b in bs} for s, bs in data_1h.items() if s != "SOL"
    }
    common_ts = sorted(sol_regime.keys())
    if len(common_ts) < lookback_h + 200:
        return {}

    eq = 100.0
    peak = eq
    max_dd = 0.0
    liquidated = False
    curve: list[tuple[int, float]] = []
    positions: dict[str, tuple[float, float, int]] = {}  # sym -> (entry_px, notional_usd, side +1/-1)
    trades = 0
    wins = 0
    gross_w = 0.0
    gross_l = 0.0
    fees_total = 0.0
    half_fee = fee_rt / 2.0

    for idx in range(lookback_h, len(common_ts)):
        t = common_ts[idx]
        reg = sol_regime.get(t, "CHOP")

        # Mark to market & liquidation check
        unreal = 0.0
        for s, (epx, notl, side) in positions.items():
            c = px_map[s].get(t)
            if c is None:
                continue
            unreal += side * notl * ((c - epx) / epx)
        cur_eq = eq + unreal
        if cur_eq <= 5.0:
            eq = 0.0
            max_dd = 100.0
            liquidated = True
            curve.append((t, eq))
            break
        peak = max(peak, cur_eq)
        max_dd = max(max_dd, (peak - cur_eq) / peak * 100.0)
        curve.append((t, cur_eq))

        if (idx - lookback_h) % rebalance_h != 0:
            continue

        # Decide target portfolio
        t_prev = common_ts[idx - lookback_h]
        ranked: list[tuple[float, str, float]] = []
        for s, mp in px_map.items():
            c_now = mp.get(t)
            c_prev = mp.get(t_prev)
            if c_now and c_prev and c_prev > 0:
                ranked.append(((c_now - c_prev) / c_prev, s, c_now))
        ranked.sort(reverse=True)

        targets: dict[str, int] = {}
        if direction == "LONG_BULL" and reg == "BULL":
            for _, s, _ in ranked[:top_k]:
                targets[s] = 1
        elif direction == "LONG_NOTBEAR" and reg != "BEAR":
            for _, s, _ in ranked[:top_k]:
                targets[s] = 1
        elif direction == "SHORT_BEAR" and reg == "BEAR":
            for _, s, _ in ranked[-top_k:]:
                targets[s] = -1
        elif direction == "LONG_SHORT":
            if reg == "BULL":
                for _, s, _ in ranked[:top_k]:
                    targets[s] = 1
            elif reg == "BEAR":
                for _, s, _ in ranked[-top_k:]:
                    targets[s] = -1

        # Close exits / flipped positions
        for s in list(positions.keys()):
            epx, notl, side = positions[s]
            if targets.get(s) != side:
                c = px_map[s].get(t, epx)
                pnl = side * notl * ((c - epx) / epx)
                f = notl * half_fee * 2.0
                net = pnl - f
                eq += net
                fees_total += f
                trades += 1
                if net > 0:
                    wins += 1
                    gross_w += net
                else:
                    gross_l += abs(net)
                del positions[s]

        # Open new targets
        if targets and eq > 10.0:
            per_slot = (eq * exposure_pct * leverage) / len(targets)
            for s, side in targets.items():
                if s in positions:
                    continue
                c = px_map[s].get(t)
                if not c:
                    continue
                positions[s] = (c, per_slot, side)

    # Close remaining at end
    t_end = common_ts[-1]
    for s, (epx, notl, side) in positions.items():
        c = px_map[s].get(t_end, epx)
        net = side * notl * ((c - epx) / epx) - notl * fee_rt
        eq += net
        trades += 1
        if net > 0:
            wins += 1
            gross_w += net
        else:
            gross_l += abs(net)

    pf = (gross_w / gross_l) if gross_l > 0 else (99.0 if gross_w > 0 else 0.0)
    return {
        "trades": trades,
        "wr_pct": round(100.0 * wins / max(trades, 1), 1),
        "end_eq": round(eq, 2),
        "ret_pct": round(eq - 100.0, 2),
        "pf": round(pf, 2),
        "max_dd_pct": round(max_dd, 1),
        "fees_usd": round(fees_total, 2),
        "liquidated": liquidated,
        "weekly": _rolling_7d_stats(curve),
    }


def sim_signal_strategy(
    dataset: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    name: str,
    entry_fn,
    exit_fn,
    *,
    side: int = 1,  # +1 LONG, -1 SHORT
    fee_rt: float = 0.0030,
    sl_pct: float = 0.08,
    trail_pct: float | None = None,
    max_hold: int = 24,
    pos_pct: float = 0.15,
    max_pos: int = 4,
    leverage: float = 1.0,
) -> dict[str, Any]:
    """Chronological portfolio simulation for fast LONG or SHORT strategies."""
    all_trades: list[dict[str, Any]] = []
    # Collect candidate trades per asset using fixed $1 notional pct returns, then run portfolio allocator
    for sym, bars in dataset.items():
        if len(bars) < 220:
            continue
        ind = build_indicators(bars)
        in_pos = False
        e_i = 0
        e_px = 0.0
        best_px = 0.0
        stop_px = 0.0
        cool = 0
        for i in range(205, len(bars) - 1):
            b = bars[i]
            reg = sol_regime.get(b.ts) or sol_regime.get((b.ts // 3600) * 3600) or "CHOP"
            if in_pos:
                held = i - e_i
                if side == 1:
                    best_px = max(best_px, b.h)
                    if trail_pct:
                        stop_px = max(stop_px, best_px * (1.0 - trail_pct))
                    stopped = b.l <= stop_px
                    xp = min(b.o, stop_px) if stopped else b.c
                else:
                    best_px = min(best_px, b.l)
                    if trail_pct:
                        stop_px = min(stop_px, best_px * (1.0 + trail_pct))
                    stopped = b.h >= stop_px
                    xp = max(b.o, stop_px) if stopped else b.c
                if stopped or exit_fn(bars, ind, i, reg, held) or held >= max_hold:
                    raw_ret = side * ((xp - e_px) / e_px)
                    net_ret = raw_ret - fee_rt
                    all_trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "net_ret": net_ret, "raw_ret": raw_ret,
                    })
                    in_pos = False
                    cool = i + 2
                continue
            if i < cool:
                continue
            if entry_fn(bars, ind, i, reg):
                in_pos = True
                e_i = i
                e_px = b.c
                best_px = b.c
                stop_px = e_px * (1.0 - sl_pct) if side == 1 else e_px * (1.0 + sl_pct)

    if not all_trades:
        return {"name": name, "trades": 0}

    all_trades.sort(key=lambda x: x["entry_ts"])
    # Chronological equity curve with slot limit & leverage
    eq = 100.0
    peak = eq
    max_dd = 0.0
    active: list[tuple[int, float]] = []  # (exit_ts, pnl_usd)
    taken: list[dict[str, Any]] = []
    liquidated = False

    # Also build hourly-ish curve points on exits
    ts_all = sorted(sol_regime.keys())
    curve: list[tuple[int, float]] = []
    ti = 0
    for idx in range(0, len(ts_all), 4):
        t = ts_all[idx]
        # Settle finished trades
        still = []
        for ex_t, pnl in active:
            if ex_t <= t:
                eq += pnl
                if eq <= 5.0:
                    eq = 0.0
                    liquidated = True
            else:
                still.append((ex_t, pnl))
        active = still
        if liquidated:
            curve.append((t, 0.0))
            max_dd = 100.0
            break
        while ti < len(all_trades) and all_trades[ti]["entry_ts"] <= t:
            tr = all_trades[ti]
            ti += 1
            if len(active) >= max_pos or tr["exit_ts"] <= t:
                continue
            notl = eq * pos_pct * leverage
            pnl = max(-eq * pos_pct, notl * tr["net_ret"])  # isolated margin cap per slot
            active.append((tr["exit_ts"], pnl))
            taken.append({**tr, "pnl": pnl})
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        curve.append((t, eq))

    for _, pnl in active:
        eq = max(0.0, eq + pnl)

    wins = sum(1 for x in taken if x["pnl"] > 0)
    gw = sum(x["pnl"] for x in taken if x["pnl"] > 0)
    gl = sum(abs(x["pnl"]) for x in taken if x["pnl"] <= 0)
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    # Ex-Top-2 PF (by net_ret)
    sorted_r = sorted(taken, key=lambda x: x["net_ret"], reverse=True)[2:]
    gw2 = sum(x["net_ret"] for x in sorted_r if x["net_ret"] > 0)
    gl2 = sum(abs(x["net_ret"]) for x in sorted_r if x["net_ret"] <= 0)
    ex2_pf = (gw2 / gl2) if gl2 > 0 else 0.0

    return {
        "name": name,
        "trades": len(taken),
        "wr_pct": round(100.0 * wins / max(len(taken), 1), 1),
        "end_eq": round(eq, 2),
        "ret_pct": round(eq - 100.0, 2),
        "pf": round(pf, 2),
        "ex2_pf": round(ex2_pf, 2),
        "max_dd_pct": round(max_dd, 1),
        "liquidated": liquidated,
        "weekly": _rolling_7d_stats(curve),
    }


def main() -> None:
    data_1h = load_history()
    data_4h = {s: resample_4h(bs) for s, bs in data_1h.items()}
    sol_regime = build_sol_regime_map(data_1h["SOL"])
    print(f"Loaded {len(data_1h)} assets | 1h bars: {sum(len(v) for v in data_1h.values())} | 4h assets: {len(data_4h)}")

    results: list[dict[str, Any]] = []

    print("\n=== PART 1: CROSS-SECTIONAL MOMENTUM ROTATION (0.30% Maker RT) ===")
    xs_configs = [
        ("XS_Top2_LB48_Reb24_BULL_1x", 48, 24, 2, "LONG_BULL", 1.0, 0.80, 0.0030),
        ("XS_Top2_LB48_Reb24_BULL_2x", 48, 24, 2, "LONG_BULL", 2.0, 0.80, 0.0010),
        ("XS_Top3_LB72_Reb24_notBEAR_1x", 72, 24, 3, "LONG_NOTBEAR", 1.0, 0.80, 0.0030),
        ("XS_ShortBot2_LB48_Reb24_BEAR_1x", 48, 24, 2, "SHORT_BEAR", 1.0, 0.80, 0.0010),
        ("XS_LS_Top2_LB48_Reb24_1x", 48, 24, 2, "LONG_SHORT", 1.0, 0.80, 0.0010),
        ("XS_LS_Top2_LB72_Reb48_2x", 72, 48, 2, "LONG_SHORT", 2.0, 0.80, 0.0010),
    ]
    for label, lb, reb, k, mode, lev, exp, fee in xs_configs:
        res = sim_xs_rotation(data_1h, sol_regime, lookback_h=lb, rebalance_h=reb, top_k=k, direction=mode, fee_rt=fee, leverage=lev, exposure_pct=exp)
        res["name"] = label
        results.append(res)
        w = res.get("weekly", {})
        print(f"  {label:32s} | N={res['trades']:3d} | Eq=${res['end_eq']:6.2f} ({res['ret_pct']:+6.1f}%) | PF={res['pf']:4.2f} | DD={res['max_dd_pct']:4.1f}% | Med7d={w.get('median_7d_pct',0):+5.2f}% | >=+10%={w.get('pct_ge_10',0):4.1f}% | Best={w.get('best_7d_pct',0):+5.1f}% | Worst={w.get('worst_7d_pct',0):+5.1f}%")

    print("\n=== PART 2: SHORT-SIDE BEAR & AGGRESSIVE BREAKOUT/BOUNCE STRATEGIES ===")
    strat_tests = [
        # SHORT: 4h breakdown in BEAR
        ("SHORT_Donch10_4h_BEAR_1x", data_4h, -1, 0.0010, 0.08, 0.10, 18, 0.20, 4, 1.0,
         lambda bs, ind, i, reg: reg == "BEAR" and bs[i].c < ind["donch_lo10"][i] and ind["adx14"][i] > 22.0 and ind["mdi14"][i] > ind["pdi14"][i],
         lambda bs, ind, i, reg, held: reg != "BEAR" or bs[i].c > ind["ema20"][i]),
        ("SHORT_Donch10_4h_BEAR_2x", data_4h, -1, 0.0010, 0.08, 0.10, 18, 0.20, 4, 2.0,
         lambda bs, ind, i, reg: reg == "BEAR" and bs[i].c < ind["donch_lo10"][i] and ind["adx14"][i] > 22.0 and ind["mdi14"][i] > ind["pdi14"][i],
         lambda bs, ind, i, reg, held: reg != "BEAR" or bs[i].c > ind["ema20"][i]),
        # SHORT: 4h overbought RSI fade in BEAR
        ("SHORT_RSI68_4h_BEAR_1x", data_4h, -1, 0.0010, 0.10, None, 20, 0.20, 4, 1.0,
         lambda bs, ind, i, reg: reg == "BEAR" and ind["rsi14"][i - 1] > 65.0 and ind["rsi14"][i] < ind["rsi14"][i - 1] - 1.5,
         lambda bs, ind, i, reg, held: ind["rsi14"][i] <= 42.0 or reg == "BULL"),
        # LONG: Fast 1h High-Volume Breakout + Tight Trail (BULL only)
        ("LONG_VolBO_1h_BULL_Trail_1x", data_1h, 1, 0.0030, 0.06, 0.08, 48, 0.20, 4, 1.0,
         lambda bs, ind, i, reg: reg == "BULL" and bs[i].c > ind["donch_hi20"][i] and bs[i].v > 2.0 * max(ind["vol_sma20"][i], 1e-9) and bs[i].c > ind["ema50"][i],
         lambda bs, ind, i, reg, held: reg == "BEAR" or bs[i].c < ind["ema20"][i]),
        # LONG: Concentrated 4h DonchKC (20% x 4 slots) 1x vs 2x vs 3x (leverage stress test!)
        ("LONG_DonchKC_4h_BULL_20pct_1x", data_4h, 1, 0.0030, 0.10, 0.14, 30, 0.20, 4, 1.0,
         lambda bs, ind, i, reg: reg == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
         lambda bs, ind, i, reg, held: reg == "BEAR" or bs[i].c < ind["donch_lo10"][i]),
        ("LONG_DonchKC_4h_BULL_Perp_2x", data_4h, 1, 0.0010, 0.10, 0.14, 30, 0.20, 4, 2.0,
         lambda bs, ind, i, reg: reg == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
         lambda bs, ind, i, reg, held: reg == "BEAR" or bs[i].c < ind["donch_lo10"][i]),
        ("LONG_DonchKC_4h_BULL_Perp_3x", data_4h, 1, 0.0010, 0.10, 0.14, 30, 0.20, 4, 3.0,
         lambda bs, ind, i, reg: reg == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
         lambda bs, ind, i, reg, held: reg == "BEAR" or bs[i].c < ind["donch_lo10"][i]),
        # LONG: Fast 1h Capitulation Crash Bounce (RSI < 22 + volume spike + green hammer)
        ("LONG_CrashBounce_1h_All_1x", data_1h, 1, 0.0030, 0.08, None, 24, 0.20, 4, 1.0,
         lambda bs, ind, i, reg: ind["rsi14"][i] < 24.0 and bs[i].c < ind["bb_lo"][i] and bs[i].c > bs[i].o and bs[i].v > 1.8 * max(ind["vol_sma20"][i], 1e-9),
         lambda bs, ind, i, reg, held: ind["rsi14"][i] >= 52.0 or bs[i].c >= ind["bb_mid"][i]),
    ]
    for name, ds, side, fee, sl, tr, mh, pp, mp, lev, efn, xfn in strat_tests:
        res = sim_signal_strategy(ds, sol_regime, name, efn, xfn, side=side, fee_rt=fee, sl_pct=sl, trail_pct=tr, max_hold=mh, pos_pct=pp, max_pos=mp, leverage=lev)
        results.append(res)
        if res.get("trades", 0) == 0:
            print(f"  {name:32s} | N=0")
            continue
        w = res.get("weekly", {})
        print(f"  {name:32s} | N={res['trades']:3d} | Eq=${res['end_eq']:6.2f} ({res['ret_pct']:+6.1f}%) | PF={res['pf']:4.2f} (Ex2={res['ex2_pf']:4.2f}) | DD={res['max_dd_pct']:4.1f}% | Med7d={w.get('median_7d_pct',0):+5.2f}% | >=+10%={w.get('pct_ge_10',0):4.1f}% | Best={w.get('best_7d_pct',0):+5.1f}% | Worst={w.get('worst_7d_pct',0):+5.1f}%")

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
