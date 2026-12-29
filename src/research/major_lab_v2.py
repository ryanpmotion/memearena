"""MajorArena Lab v2 — Refined Strategy Roster (Uses Cached 16-Asset 208d History).

Tests:
  1. `donch_kc_4h_bull` (already PF 2.23 / Ex2PF 1.81)
  2. `donch_turtle_4h_bull` (already PF 2.10 / Ex2PF 1.79)
  3. `ema_pullback_4h_bull` vs `notBEAR` (positive both IS & OOS!)
  4. `short_trend_4h_bear` (BTC BEAR breakdown short: majors trend down cleanly)
  5. `connors_rsi2_4h_bull` (BTC BULL-gated RSI(2) mean reversion)
  6. `bb_reclaim_4h_bull` (BTC BULL-gated BB lower reclaim)
  7. `xs_rot_4h_cash` (Cross-sectional momentum top-3 rotation when BTC BULL/CHOP, PAXG/cash in BEAR)
  8. `supertrend_4h_bull` (BTC BULL-gated Supertrend 10,3)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.research.major_lab import (
    Bar,
    DATA_DIR,
    NOTIONAL_USD,
    build_btc_regime_map,
    build_major_indicators,
    ensure_dataset,
    resample_4h,
    simulate_strategy,
)


def simulate_xs_rotation(
    dataset: dict[str, list[Bar]],
    regime_map: dict[int, str],
    *,
    top_k: int = 3,
    lookback_4h: int = 42,  # 7 days
    rebal_4h: int = 18,     # 3 days
    slot_usd: float = 16.0,
    rt_cost_pct: float = 0.0010,
) -> dict[str, Any]:
    """Weekly/3-day risk-adjusted momentum rotation into top-K majors; PAXG or cash in BEAR."""
    data_4h = {sym: resample_4h(bars) for sym, bars in dataset.items() if sym != "PAXG"}
    paxg_4h = resample_4h(dataset["PAXG"]) if "PAXG" in dataset else []
    paxg_map = {b.ts: b.c for b in paxg_4h}

    ts_sets = [set(b.ts for b in bs) for bs in data_4h.values()]
    common_ts = sorted(set.intersection(*ts_sets))
    idx_map = {sym: {b.ts: b.c for b in bs} for sym, bs in data_4h.items()}

    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    holdings: dict[str, float] = {}  # sym -> units (incl PAXG)
    cash = 100.0
    trades = 0
    fees = 0.0
    wins = 0
    losses = 0
    leg_fee = rt_cost_pct / 2.0

    for i in range(lookback_4h, len(common_ts), rebal_4h):
        ts = common_ts[i]
        reg = regime_map.get(ts, "CHOP")

        # Mark to market
        cur_eq = cash
        for s, units in holdings.items():
            px = paxg_map.get(ts, 0.0) if s == "PAXG" else idx_map[s].get(ts, 0.0)
            cur_eq += units * px

        # Choose target allocation
        targets: dict[str, float] = {}
        if reg == "BULL":
            prev_ts = common_ts[i - lookback_4h]
            scores = []
            for sym in data_4h:
                p0 = idx_map[sym][prev_ts]
                p1 = idx_map[sym][ts]
                ret = (p1 - p0) / p0 if p0 > 0 else -1.0
                scores.append((ret, sym))
            scores.sort(reverse=True)
            chosen = [s for r, s in scores[:top_k] if r > 0]
            if chosen:
                alloc = min(cur_eq * 0.60, slot_usd * len(chosen)) / len(chosen)
                for s in chosen:
                    targets[s] = alloc
        elif reg == "CHOP" and paxg_map.get(ts, 0.0) > 0:
            targets["PAXG"] = min(cur_eq * 0.30, slot_usd * 2)
        # BEAR -> 100% cash

        # Sell exited holdings
        for s in list(holdings.keys()):
            if s not in targets:
                px = paxg_map[ts] if s == "PAXG" else idx_map[s][ts]
                val = holdings.pop(s) * px
                f = val * leg_fee
                cash += val - f
                fees += f
                trades += 1

        # Buy new targets
        for s, usd in targets.items():
            if s not in holdings and cash >= usd:
                px = paxg_map[ts] if s == "PAXG" else idx_map[s][ts]
                f = usd * leg_fee
                cash -= usd
                holdings[s] = (usd - f) / px
                fees += f
                trades += 1

        eq = cash + sum(
            u * (paxg_map[ts] if s == "PAXG" else idx_map[s][ts])
            for s, u in holdings.items()
        )
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    days = (common_ts[-1] - common_ts[lookback_4h]) / 86400.0 if len(common_ts) > lookback_4h else 1.0
    net = eq - 100.0
    return {
        "name": "xs_rot_4h_bull_paxg",
        "timeframe": "4h",
        "direction": "LONG",
        "n": trades,
        "trades_per_day": round(trades / days, 2),
        "net_usd": round(net, 2),
        "max_dd_pct": round(max_dd, 2),
        "fees_usd": round(fees, 2),
        "days": round(days, 1),
        "pct_per_day": round(net / days, 4),
    }


def main() -> None:
    dataset = ensure_dataset(refresh=False)
    regime_map = build_btc_regime_map(dataset["BTC"])

    specs = [
        ("donch_kc_4h_bull", "4h", "LONG", 0.08, 48, lambda bs, ind, i, r: (
            r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i]
            and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i]
            and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            r == "BEAR" or bs[i].c < ind["donch_lo10"][i],
        )),
        ("donch_turtle_4h_bull", "4h", "LONG", 0.08, 48, lambda bs, ind, i, r: (
            r == "BULL" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 20.0,
            bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
        )),
        ("ema_pullback_4h_bull", "4h", "LONG", 0.08, 36, lambda bs, ind, i, r: (
            r == "BULL" and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
            and bs[i].l <= ind["ema21"][i] and bs[i].c > ind["ema21"][i] and bs[i].c > bs[i].o,
            bs[i].c < ind["ema55"][i] or r == "BEAR",
        )),
        ("ema_pullback_4h_nb", "4h", "LONG", 0.08, 36, lambda bs, ind, i, r: (
            r != "BEAR" and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
            and bs[i].l <= ind["ema21"][i] and bs[i].c > ind["ema21"][i] and bs[i].c > bs[i].o,
            bs[i].c < ind["ema55"][i],
        )),
        ("supertrend_4h_bull", "4h", "LONG", 0.08, 48, lambda bs, ind, i, r: (
            r == "BULL" and ind["st"][i] == 1 and ind["st"][i - 1] == -1 and ind["adx14"][i] > 18.0,
            ind["st"][i] == -1 or r == "BEAR",
        )),
        ("connors_rsi2_4h_bull", "4h", "LONG", 0.06, 24, lambda bs, ind, i, r: (
            r == "BULL" and bs[i].c > ind["ema200"][i] and ind["rsi2"][i] < 12.0,
            bs[i].c > ind["sma5"][i] or ind["rsi2"][i] > 70.0 or r == "BEAR",
        )),
        ("bb_reclaim_4h_bull", "4h", "LONG", 0.06, 24, lambda bs, ind, i, r: (
            r == "BULL" and bs[i].c < ind["bb_lo"][i] and bs[i].c > bs[i].o and ind["rsi14"][i] < 40.0,
            bs[i].c >= ind["sma20"][i] or r == "BEAR",
        )),
        ("short_donch_4h_bear", "4h", "SHORT", 0.08, 42, lambda bs, ind, i, r: (
            r == "BEAR" and ind["ema20"][i] < ind["ema50"][i] and bs[i].c < ind["ema200"][i]
            and ind["adx14"][i] > 22.0 and ind["mdi14"][i] > ind["pdi14"][i]
            and bs[i].c < ind["donch_lo10"][i],
            r != "BEAR" or bs[i].c > ind["ema20"][i],
        )),
        ("short_st_4h_bear", "4h", "SHORT", 0.08, 48, lambda bs, ind, i, r: (
            r == "BEAR" and ind["st"][i] == -1 and ind["st"][i - 1] == 1 and ind["adx14"][i] > 20.0,
            ind["st"][i] == 1 or r != "BEAR",
        )),
        ("short_ema_pb_4h_bear", "4h", "SHORT", 0.08, 36, lambda bs, ind, i, r: (
            r == "BEAR" and ind["ema21"][i] < ind["ema55"][i] < ind["ema200"][i]
            and bs[i].h >= ind["ema21"][i] and bs[i].c < ind["ema21"][i] and bs[i].c < bs[i].o,
            bs[i].c > ind["ema55"][i] or r == "BULL",
        )),
    ]

    rows = [
        simulate_strategy(n, dataset, regime_map, fn, timeframe=tf, direction=d, sl_pct=sl, max_hold_bars=mh, rt_cost_pct=0.0010)
        for n, tf, d, sl, mh, fn in specs
    ]
    rows.sort(key=lambda x: (x["ex2_pf"], x["pf"], x["net_usd"]), reverse=True)

    print("| Strategy | TF | Dir | N | Tr/d | WR% | Net $ | PF | Ex2PF | IS Net | OOS Net | MaxDD% | Drag% |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| `{r['name']}` | {r['timeframe']} | {r['direction']} | {r['n']} | {r['trades_per_day']:.2f} | "
            f"{r['wr_pct']:.1f}% | `${r['net_usd']:+.2f}` | {r['pf']:.2f} | {r['ex2_pf']:.2f} | "
            f"`${r['is_net']:+.2f}` | `${r['oos_net']:+.2f}` | {r['max_dd_pct']:.1f}% | {r['fee_drag_pct']:.1f}% |"
        )

    xs = simulate_xs_rotation(dataset, regime_map)
    print("\nCross-Sectional Rotation:", json.dumps(xs, indent=2))

    Path("data/major_lab_v2_results.json").write_text(json.dumps({"strategies": rows, "xs_rotation": xs}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
