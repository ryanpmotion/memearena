"""Continuous Self-Improvement Engine (Champion/Challenger Tournament).

Refreshes the 180-208d multi-regime 1h/4h dataset (optional `--refresh`),
runs all validated strategies across both realistic Solana DEX costs (0.90% RT
+ $0.02 gas) and Limit/CEX maker costs (0.30% RT), enforces strict
anti-overfitting promotion gates (Ex-Top-2, PSR/DSR with persistent trial
accounting, CSCV/PBO, and rolling walk-forward), and writes
`data/lab_leaderboard.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from src.research.dataset_builder import build_dataset
from src.research.lab_v7_tournament import (
    build_sol_regime_map,
    calc_stats,
    ex_top_k,
    load_history,
    resample_4h,
)
from src.research.lab_v8_regime_meta import portfolio_sim, sim_costed
from src.research.stats_rigor import (
    append_trial_log,
    build_daily_return_series,
    cscv_pbo,
    deflated_sharpe_ratio,
    rolling_walk_forward,
    sharpe_non_annualized,
    total_logged_trials,
)

# Honest floor accounting for Labs v1-v10 parameter variants tested prior to trials_log.jsonl
MEME_HISTORICAL_TRIALS_FLOOR = 55


def evaluate_champion_challengers(*, record_trials: bool = True) -> dict[str, Any]:
    ds1h = load_history()
    if "SOL" not in ds1h:
        raise RuntimeError("Missing SOL history. Run with --refresh first.")
    ds4h = {s: resample_4h(bs) for s, bs in ds1h.items()}
    sol_reg = build_sol_regime_map(ds1h["SOL"])
    start_ts = ds1h["SOL"][0].ts
    end_ts = ds1h["SOL"][-1].ts
    days = (end_ts - start_ts) / 86400.0

    def _run_suite(fee: float, slip: float, gas: float) -> dict[str, list[dict[str, Any]]]:
        return {
            "donch_kc_4h": sim_costed(
                ds4h, sol_reg,
                lambda bs, ind, i, r: r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
                lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
                swap_fee=fee, slip=slip, gas=gas, atr_sl_mult=2.5, chandelier_atr=3.0, max_hold=60, exit_on_bear=True,
            ),
            "rsi_swing_4h": sim_costed(
                ds4h, sol_reg,
                lambda bs, ind, i, r: r != "BEAR" and ind["rsi14"][i - 1] < 38 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.5,
                lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0,
                swap_fee=fee, slip=slip, gas=gas, hard_sl_pct=0.12, max_hold=24, exit_on_bear=False,
            ),
            "nfi_bull_1h": sim_costed(
                ds1h, sol_reg,
                lambda bs, ind, i, r: r == "BULL" and bs[i].c < ind["ema26"][i] * 0.965 and bs[i].c < ind["bb_lo"][i] and ind["rsi14"][i] < 36 and ind["willr14"][i] < -80 and (ind["ewo"][i] > -10 or ind["ewo"][i] > ind["ewo"][i - 1]) and bs[i].c > bs[i].o,
                lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0 or (bs[i].c >= ind["bb_mid"][i] and u > 0.025),
                swap_fee=fee, slip=slip, gas=gas, atr_sl_mult=2.5, atr_sl_bounds=(0.07, 0.14), trail_activate=0.04, trail_dist=0.03, max_hold=48, cooldown=6, exit_on_bear=True,
            ),
            "sma_ewo_bull_1h": sim_costed(
                ds1h, sol_reg,
                lambda bs, ind, i, r: r == "BULL" and bs[i].c < ind["sma14"][i] * 0.965 and bs[i].v >= 0.8 * ind["vol_sma20"][i] and ((ind["ewo"][i] > 2.0 and ind["rsi14"][i] < 50) or (ind["ewo"][i] < -8.0 and ind["rsi14"][i] < 30)),
                lambda bs, ind, i, h, u: bs[i].c > ind["sma18"][i] * 1.025,
                swap_fee=fee, slip=slip, gas=gas, hard_sl_pct=0.10, trail_activate=0.04, trail_dist=0.018, max_hold=36, cooldown=6, exit_on_bear=True,
            ),
        }

    dex_suite = _run_suite(0.0025, 0.0020, 0.01)
    lim_suite = _run_suite(0.0010, 0.0005, 0.0)

    if record_trials:
        n_trials = max(
            total_logged_trials("meme_arena", baseline_floor=MEME_HISTORICAL_TRIALS_FLOOR),
            append_trial_log("meme_arena", len(dex_suite), note="auto_tuner weekly tournament"),
        )
    else:
        n_trials = total_logged_trials("meme_arena", baseline_floor=MEME_HISTORICAL_TRIALS_FLOOR)

    def _grade(suite: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        daily_map = {
            name: build_daily_return_series(tr, start_ts, end_ts, starting_eq=100.0)
            for name, tr in suite.items()
        }
        trial_srs = [sharpe_non_annualized(arr) for arr in daily_map.values()]
        pbo_info = cscv_pbo(daily_map, n_partitions=8)
        rows = []
        for name, tr in suite.items():
            st = calc_stats(tr, days)
            ex = calc_stats(ex_top_k(tr, 2), days)
            dsr = deflated_sharpe_ratio(daily_map[name], n_trials, trial_srs=trial_srs)
            wf = rolling_walk_forward(tr, start_ts, end_ts, window_days=60.0, step_days=20.0)
            promoted = (st["n"] >= 20 and st["pf"] >= 1.25 and ex["net"] > 0.0 and st["dd"] <= 18.0)
            rigor_promoted = (
                promoted
                and dsr["dsr"] >= 0.90
                and wf["pass_ratio"] >= 0.60
                and (pbo_info["pbo"] is None or pbo_info["pbo"] <= 0.35)
            )
            rows.append({
                "strategy": name,
                "promoted": promoted,
                "rigor_promoted": rigor_promoted,
                "full": st,
                "ex_top2": ex,
                "dsr": dsr,
                "walk_forward": wf,
            })
        rows.sort(key=lambda r: (r["rigor_promoted"], r["promoted"], r["dsr"]["dsr"], r["ex_top2"]["pf"]), reverse=True)
        return rows, pbo_info

    dex_rows, dex_pbo = _grade(dex_suite)
    lim_rows, lim_pbo = _grade(lim_suite)

    dex_comb = [t for v in dex_suite.values() for t in v]
    lim_comb = [t for v in lim_suite.values() for t in v]
    return {
        "updated_at": time.time(),
        "assets": len(ds1h),
        "days": round(days, 1),
        "num_trials_accounted": n_trials,
        "dex_cost_model": "0.25% swap + 0.20% slip + $0.01 gas per leg (~0.90% RT)",
        "limit_cost_model": "0.10% fee + 0.05% slip + $0.00 gas per leg (~0.30% RT)",
        "dex_pbo": dex_pbo,
        "limit_pbo": lim_pbo,
        "dex_leaderboard": dex_rows,
        "limit_leaderboard": lim_rows,
        "portfolio_dex_12_60": portfolio_sim(dex_comb, 100.0, 0.12, 0.60, 1, days),
        "portfolio_limit_12_60": portfolio_sim(lim_comb, 100.0, 0.12, 0.60, 1, days),
        "portfolio_limit_16_80": portfolio_sim(lim_comb, 100.0, 0.16, 0.80, 1, days),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MemeArena continuous self-improvement tournament")
    parser.add_argument("--refresh", action="store_true", help="Refresh 180d 1h OHLCV dataset before scoring")
    parser.add_argument("--no-log-trials", action="store_true", help="Do not append to data/trials_log.jsonl")
    args = parser.parse_args()
    if args.refresh:
        build_dataset(days=180, force=True)
    res = evaluate_champion_challengers(record_trials=not args.no_log_trials)
    out_path = Path("data/lab_leaderboard.json")
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({res['assets']} assets, {res['days']}d, N_trials={res['num_trials_accounted']})")
    print(f"DEX CSCV PBO={res['dex_pbo'].get('pbo')} | Limit/CEX CSCV PBO={res['limit_pbo'].get('pbo')}")
    print("\nDEX Leaderboard (0.90% RT):")
    for r in res["dex_leaderboard"]:
        st, ex, dsr, wf = r["full"], r["ex_top2"], r["dsr"], r["walk_forward"]
        badge = "RIGOR" if r["rigor_promoted"] else ("PROMOTE" if r["promoted"] else "WATCH")
        print(
            f"  [{badge:7s}] {r['strategy']:16s} N={st['n']:3d} PF={st['pf']:.2f} "
            f"Net=${st['net']:+6.2f} ExTop2=${ex['net']:+6.2f} ({ex['pf']:.2f}) "
            f"DD={st['dd']:4.1f}% DSR={dsr['dsr']:.2f} WF={wf['profitable_windows']}/{wf['active_windows']}"
        )
    print("\nLimit/CEX Leaderboard (0.30% RT):")
    for r in res["limit_leaderboard"]:
        st, ex, dsr, wf = r["full"], r["ex_top2"], r["dsr"], r["walk_forward"]
        badge = "RIGOR" if r["rigor_promoted"] else ("PROMOTE" if r["promoted"] else "WATCH")
        print(
            f"  [{badge:7s}] {r['strategy']:16s} N={st['n']:3d} PF={st['pf']:.2f} "
            f"Net=${st['net']:+6.2f} ExTop2=${ex['net']:+6.2f} ({ex['pf']:.2f}) "
            f"DD={st['dd']:4.1f}% DSR={dsr['dsr']:.2f} WF={wf['profitable_windows']}/{wf['active_windows']}"
        )
    p = res["portfolio_limit_16_80"]
    c10 = f"${p['cap_10d']:,.0f}" if math.isfinite(p["cap_10d"]) else "N/A"
    c20 = f"${p['cap_20d']:,.0f}" if math.isfinite(p["cap_20d"]) else "N/A"
    print(f"\nLimit/CEX Portfolio (16%/80%): End=${p['end_eq']:.2f} ({p['total_ret_pct']:+.1f}%), Daily={p['daily_pct']:+.3f}%, DD={p['max_dd_pct']:.1f}%, Cap$10/d={c10}, Cap$20/d={c20}")


if __name__ == "__main__":
    main()
