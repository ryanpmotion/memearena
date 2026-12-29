"""MajorArena Weekly Self-Improvement Engine (Champion/Challenger Tournament).

Completely separate from MemeArena's `src/research/auto_tuner.py` and
`data/lab_leaderboard.json`.

Refreshes the 208-day 16-major Binance Vision 1h/4h dataset (optional `--refresh`),
scores the 5 live `/major` strategies plus challengers at 0.10% CEX Maker RT,
enforces strict anti-overfitting promotion gates (`N >= 25`, `PF >= 1.25`,
`Ex2PF > 1.0`, `MaxDD <= 16%`), and writes `data/major_lab_leaderboard.json`.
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

LEADERBOARD_PATH = Path("data/major_lab_leaderboard.json")


def evaluate_major_tournament(refresh: bool = False) -> dict[str, Any]:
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

    rows: list[dict[str, Any]] = []
    for name, is_live, tf, direction, sl, mh, fn in specs:
        res = simulate_strategy(
            name, dataset, regime_map, fn,
            timeframe=tf, direction=direction, sl_pct=sl, max_hold_bars=mh, rt_cost_pct=0.0010,
        )
        promoted = (
            res["n"] >= 25
            and res["pf"] >= 1.25
            and res["ex2_pf"] > 1.0
            and res["max_dd_pct"] <= 16.0
        )
        res["live"] = is_live
        res["promoted"] = promoted
        rows.append(res)

    rows.sort(key=lambda r: (r["promoted"], r["ex2_pf"], r["pf"], r["net_usd"]), reverse=True)

    live_rows = [r for r in rows if r["live"]]
    days = live_rows[0]["days"] if live_rows else round(len(btc) / 24.0, 1)
    comb_net = sum(r["net_usd"] for r in live_rows)
    comb_pct_day = (comb_net / (len(live_rows) * 100.0)) / max(days, 1.0) * 100.0 if live_rows else 0.0

    return {
        "updated_at": time.time(),
        "assets": len(dataset),
        "days": days,
        "cost_model": "0.10% RT (5 bps/leg CEX Maker/Limit)",
        "btc_regimes": reg_counts,
        "leaderboard": rows,
        "live_combined_net_usd": round(comb_net, 2),
        "live_pct_per_day": round(comb_pct_day, 4),
        "cap_for_15_1x": round(15.0 / (comb_pct_day / 100.0), 0) if comb_pct_day > 0 else 0.0,
        "cap_for_20_1x": round(20.0 / (comb_pct_day / 100.0), 0) if comb_pct_day > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MajorArena weekly self-improvement tournament")
    parser.add_argument("--refresh", action="store_true", help="Refresh 208d Binance Vision 1h dataset")
    args = parser.parse_args()

    res = evaluate_major_tournament(refresh=args.refresh)
    LEADERBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"Saved {LEADERBOARD_PATH} ({res['assets']} majors, {res['days']}d, {res['cost_model']})")
    print("\nMajorArena Leaderboard (0.10% Maker RT):")
    for r in res["leaderboard"]:
        badge = "PROMOTE" if r["promoted"] else "WATCH"
        tag = "LIVE" if r["live"] else "CHAL"
        print(
            f"  [{badge:7s}|{tag}] {r['name']:22s} {r['direction']:5s} "
            f"N={r['n']:3d} PF={r['pf']:.2f} Ex2PF={r['ex2_pf']:.2f} "
            f"Net=${r['net_usd']:+6.2f} DD={r['max_dd_pct']:4.1f}% WR={r['wr_pct']:4.1f}%"
        )
    print(
        f"\nLive 5-Sleeve Combined: Net=${res['live_combined_net_usd']:+.2f} on $500 "
        f"({res['live_pct_per_day']:+.4f}%/d) | Cap $15/d=${res['cap_for_15_1x']:,.0f} (1x) | "
        f"Cap $20/d=${res['cap_for_20_1x']:,.0f} (1x)"
    )


if __name__ == "__main__":
    main()
