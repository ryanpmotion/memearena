"""MajorArena Weekly Self-Improvement Engine (Champion/Challenger Tournament).

Completely separate from MemeArena's `src/research/auto_tuner.py` and
`data/lab_leaderboard.json`.

Refreshes the 208-day 16-major Binance Vision 1h/4h dataset (optional `--refresh`),
scores the 5 live `/major` strategies plus challengers at 0.10% CEX Maker RT,
enforces strict anti-overfitting promotion gates (`N >= 25`, `PF >= 1.25`,
`Ex2PF > 1.0`, `MaxDD <= 16%`, plus Tier 1 `DSR`, `CSCV/PBO`, and rolling
walk-forward), and writes `data/major_lab_leaderboard.json`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

from src.research.major_lab import (
    build_btc_regime_map,
    ensure_dataset,
    simulate_strategy,
)
from src.research.stats_rigor import (
    append_trial_log,
    build_daily_return_series,
    cscv_pbo,
    deflated_sharpe_ratio,
    rolling_walk_forward,
    sharpe_non_annualized,
    total_logged_trials,
)

LEADERBOARD_PATH = Path("data/major_lab_leaderboard.json")
MAJOR_HISTORICAL_TRIALS_FLOOR = 30


def evaluate_major_tournament(refresh: bool = False, *, record_trials: bool = True) -> dict[str, Any]:
    dataset = ensure_dataset(refresh=refresh, total_bars=5000)
    btc = dataset["BTC"]
    regime_map = build_btc_regime_map(btc)
    reg_counts = {"BULL": 0, "CHOP": 0, "BEAR": 0}
    for v in regime_map.values():
        reg_counts[v] = reg_counts.get(v, 0) + 1

    # Champions (5 live on /major) + Challengers (monitored weekly)
    specs: list[tuple[str, bool, str, str, float, int, Callable]] = [
        ("donch_kc_4h_bull", True, "4h", "LONG", 0.08, 48, lambda bs, ind, i, r: (
            r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i]
            and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i]
            and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            r == "BEAR" or bs[i].c < ind["donch_lo10"][i],
        )),
        ("donch_turtle_4h_bull", True, "4h", "LONG", 0.08, 48, lambda bs, ind, i, r: (
            r == "BULL" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 20.0,
            bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
        )),
        ("connors_rsi2_4h_bull", True, "4h", "LONG", 0.06, 24, lambda bs, ind, i, r: (
            r == "BULL" and bs[i].c > ind["ema200"][i] and ind["rsi2"][i] < 12.0,
            bs[i].c > ind["sma5"][i] or ind["rsi2"][i] > 70.0 or r == "BEAR",
        )),
        ("ema_pullback_4h_bull", True, "4h", "LONG", 0.08, 36, lambda bs, ind, i, r: (
            r == "BULL" and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
            and bs[i].l <= ind["ema21"][i] and bs[i].c > ind["ema21"][i] and bs[i].c > bs[i].o,
            bs[i].c < ind["ema55"][i] or r == "BEAR",
        )),
        ("short_ema_pb_4h_bear", True, "4h", "SHORT", 0.08, 36, lambda bs, ind, i, r: (
            r == "BEAR" and ind["ema21"][i] < ind["ema55"][i] < ind["ema200"][i]
            and bs[i].h >= ind["ema21"][i] and bs[i].c < ind["ema21"][i] and bs[i].c < bs[i].o,
            bs[i].c > ind["ema55"][i] or r == "BULL",
        )),
        # Challengers
        ("ema_pullback_4h_nb", False, "4h", "LONG", 0.08, 36, lambda bs, ind, i, r: (
            r != "BEAR" and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
            and bs[i].l <= ind["ema21"][i] and bs[i].c > ind["ema21"][i] and bs[i].c > bs[i].o,
            bs[i].c < ind["ema55"][i],
        )),
        ("short_st_4h_bear", False, "4h", "SHORT", 0.08, 48, lambda bs, ind, i, r: (
            r == "BEAR" and ind["st"][i] == -1 and ind["st"][i - 1] == 1 and ind["adx14"][i] > 20.0,
            ind["st"][i] == 1 or r != "BEAR",
        )),
        ("chop_bb_z_4h", False, "4h", "LONG", 0.06, 24, lambda bs, ind, i, r: (
            r == "CHOP" and ind["z20"][i] < -1.8 and ind["rsi14"][i] < 38.0 and bs[i].c > bs[i].o,
            ind["z20"][i] >= 0.0 or r == "BEAR",
        )),
    ]

    if record_trials:
        n_trials = max(
            total_logged_trials("major_arena", baseline_floor=MAJOR_HISTORICAL_TRIALS_FLOOR),
            append_trial_log("major_arena", len(specs), note="major_auto_tuner weekly tournament"),
        )
    else:
        n_trials = total_logged_trials("major_arena", baseline_floor=MAJOR_HISTORICAL_TRIALS_FLOOR)

    rows: list[dict[str, Any]] = []
    daily_map: dict[str, list[float]] = {}
    trade_meta: dict[str, tuple[list[dict[str, Any]], float, float]] = {}
    for name, is_live, tf, direction, sl, mh, fn in specs:
        res = simulate_strategy(
            name, dataset, regime_map, fn,
            timeframe=tf, direction=direction, sl_pct=sl, max_hold_bars=mh,
            rt_cost_pct=0.0010, include_trades=True,
        )
        trades = res.pop("_trades", [])
        s_ts = res.pop("_start_ts", btc[0].ts)
        e_ts = res.pop("_end_ts", btc[-1].ts)
        daily_map[name] = build_daily_return_series(trades, s_ts, e_ts, starting_eq=100.0)
        trade_meta[name] = (trades, s_ts, e_ts)
        res["live"] = is_live
        rows.append(res)

    trial_srs = [sharpe_non_annualized(arr) for arr in daily_map.values()]
    pbo_info = cscv_pbo(daily_map, n_partitions=8)

    for res in rows:
        name = res["name"]
        trades, s_ts, e_ts = trade_meta[name]
        dsr = deflated_sharpe_ratio(daily_map[name], n_trials, trial_srs=trial_srs)
        wf = rolling_walk_forward(trades, s_ts, e_ts, window_days=60.0, step_days=20.0)
        promoted = (
            res["n"] >= 25
            and res["pf"] >= 1.25
            and res["ex2_pf"] > 1.0
            and res["max_dd_pct"] <= 16.0
        )
        rigor_promoted = (
            promoted
            and dsr["dsr"] >= 0.90
            and wf["pass_ratio"] >= 0.60
            and (pbo_info["pbo"] is None or pbo_info["pbo"] <= 0.35)
        )
        res["promoted"] = promoted
        res["rigor_promoted"] = rigor_promoted
        res["dsr"] = dsr
        res["walk_forward"] = wf

    rows.sort(key=lambda r: (r["rigor_promoted"], r["promoted"], r["dsr"]["dsr"], r["ex2_pf"], r["pf"]), reverse=True)

    live_rows = [r for r in rows if r["live"]]
    days = live_rows[0]["days"] if live_rows else round(len(btc) / 24.0, 1)
    comb_net = sum(r["net_usd"] for r in live_rows)
    comb_pct_day = (comb_net / (len(live_rows) * 100.0)) / max(days, 1.0) * 100.0 if live_rows else 0.0

    return {
        "updated_at": time.time(),
        "assets": len(dataset),
        "days": days,
        "num_trials_accounted": n_trials,
        "cost_model": "0.10% RT (5 bps/leg CEX Maker/Limit)",
        "btc_regimes": reg_counts,
        "pbo": pbo_info,
        "leaderboard": rows,
        "live_combined_net_usd": round(comb_net, 2),
        "live_pct_per_day": round(comb_pct_day, 4),
        "cap_for_15_1x": round(15.0 / (comb_pct_day / 100.0), 0) if comb_pct_day > 0 else 0.0,
        "cap_for_20_1x": round(20.0 / (comb_pct_day / 100.0), 0) if comb_pct_day > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MajorArena weekly self-improvement tournament")
    parser.add_argument("--refresh", action="store_true", help="Refresh 208d Binance Vision 1h dataset")
    parser.add_argument("--no-log-trials", action="store_true", help="Do not append to data/trials_log.jsonl")
    args = parser.parse_args()

    res = evaluate_major_tournament(refresh=args.refresh, record_trials=not args.no_log_trials)
    LEADERBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"Saved {LEADERBOARD_PATH} ({res['assets']} majors, {res['days']}d, "
        f"N_trials={res['num_trials_accounted']}, PBO={res['pbo'].get('pbo')})"
    )
    print("\nMajorArena Leaderboard (0.10% Maker RT):")
    for r in res["leaderboard"]:
        badge = "RIGOR" if r["rigor_promoted"] else ("PROMOTE" if r["promoted"] else "WATCH")
        tag = "LIVE" if r["live"] else "CHAL"
        dsr = r["dsr"]["dsr"]
        wf = r["walk_forward"]
        print(
            f"  [{badge:7s}|{tag}] {r['name']:22s} {r['direction']:5s} "
            f"N={r['n']:3d} PF={r['pf']:.2f} Ex2PF={r['ex2_pf']:.2f} "
            f"Net=${r['net_usd']:+6.2f} DD={r['max_dd_pct']:4.1f}% DSR={dsr:.2f} "
            f"WF={wf['profitable_windows']}/{wf['active_windows']}"
        )
    print(
        f"\nLive 5-Sleeve Combined: Net=${res['live_combined_net_usd']:+.2f} on $500 "
        f"({res['live_pct_per_day']:+.4f}%/d) | Cap $15/d=${res['cap_for_15_1x']:,.0f} (1x) | "
        f"Cap $20/d=${res['cap_for_20_1x']:,.0f} (1x)"
    )


if __name__ == "__main__":
    main()
