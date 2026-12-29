"""MajorArena Lab v3 — CHOP Alpha, PAXG Gold Trend, Chandelier Exits & Sizing.

Tests concrete profitability upgrades on the cached 16-asset 208.3d dataset:
  1. CHOP-regime alpha (currently 28.2% of time sits in cash!):
     - `chop_bb_z_4h`      (CHOP-only mean reversion: Z<-1.8, RSI<38 -> Z>=0)
     - `chop_rsi2_4h`      (CHOP-only Connors RSI(2)<10 -> SMA5)
     - `chop_donch_4h`     (CHOP-only breakout)
     - `paxg_trend_4h`     (PAXG tokenized gold ALWAYS-ON trend/Donchian breakout!)
  2. Chandelier ATR Trailing Exits on our top 3 winners vs fixed SL:
     - `donch_kc_4h_bull`  with Chandelier 2.5× / 3.0× / 3.5× ATR
     - `donch_turtle_4h_bull` with Chandelier 2.5× / 3.0× / 3.5× ATR
     - `short_ema_pb_4h_bear` with Chandelier 2.5× / 3.0× ATR
  3. Volatility-scaled / conservative portfolio sizing check for $15-$20/day.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from src.research.major_lab import (
    Bar,
    NOTIONAL_USD,
    build_btc_regime_map,
    build_major_indicators,
    ensure_dataset,
    resample_4h,
    simulate_strategy,
)


def simulate_with_chandelier(
    name: str,
    dataset: dict[str, list[Bar]],
    regime_map: dict[int, str],
    fn: Callable[[list[Bar], dict[str, list[Any]], int, str], tuple[bool, bool]],
    *,
    direction: str = "LONG",
    sl_pct: float = 0.08,
    chand_mult: float | None = 3.0,
    chand_lookback: int = 14,
    max_hold_bars: int = 48,
    rt_cost_pct: float = 0.0010,
    only_symbols: set[str] | None = None,
) -> dict[str, Any]:
    trades: list[dict[str, Any]] = []
    min_ts = min(b[0].ts for b in dataset.values())
    max_ts = max(b[-1].ts for b in dataset.values())
    mid_ts = (min_ts + max_ts) // 2
    days = max((max_ts - min_ts) / 86400.0, 1.0)
    leg_fee = rt_cost_pct / 2.0

    for sym, bars1h in dataset.items():
        if only_symbols is not None and sym not in only_symbols:
            continue
        bars = resample_4h(bars1h)
        if len(bars) < 220:
            continue
        ind = build_major_indicators(bars)
        in_pos = False
        entry_px = 0.0
        entry_i = 0
        entry_ts = 0
        peak_h = 0.0
        trough_l = 0.0
        for i in range(210, len(bars) - 1):
            reg = regime_map.get(bars[i].ts, "CHOP")
            buy, sell = fn(bars, ind, i, reg)
            nxt = bars[i + 1]
            if not in_pos:
                if buy:
                    in_pos = True
                    entry_px = nxt.o
                    entry_i = i + 1
                    entry_ts = nxt.ts
                    peak_h = nxt.h
                    trough_l = nxt.l
            else:
                exit_px = 0.0
                if direction == "LONG":
                    stop_px = entry_px * (1.0 - sl_pct)
                    if chand_mult is not None:
                        hh = max(peak_h, max(b.h for b in bars[max(entry_i, i - chand_lookback + 1) : i + 1]))
                        c_stop = hh - chand_mult * ind["atr14"][i]
                        stop_px = max(stop_px, c_stop)
                    if nxt.l <= stop_px:
                        exit_px = stop_px
                    elif sell or (i + 1 - entry_i) >= max_hold_bars:
                        exit_px = nxt.o
                    peak_h = max(peak_h, nxt.h)
                else:
                    stop_px = entry_px * (1.0 + sl_pct)
                    if chand_mult is not None:
                        ll = min(trough_l, min(b.l for b in bars[max(entry_i, i - chand_lookback + 1) : i + 1]))
                        c_stop = ll + chand_mult * ind["atr14"][i]
                        stop_px = min(stop_px, c_stop)
                    if nxt.h >= stop_px:
                        exit_px = stop_px
                    elif sell or (i + 1 - entry_i) >= max_hold_bars:
                        exit_px = nxt.o
                    trough_l = min(trough_l, nxt.l)

                if exit_px > 0:
                    raw_ret = (exit_px - entry_px) / entry_px if direction == "LONG" else (entry_px - exit_px) / entry_px
                    gross = NOTIONAL_USD * raw_ret
                    fee = NOTIONAL_USD * (leg_fee * 2.0)
                    trades.append({
                        "sym": sym, "entry_ts": entry_ts, "exit_ts": nxt.ts,
                        "gross": gross, "fee": fee, "net": gross - fee,
                    })
                    in_pos = False

    def _stats(ts: list[dict[str, Any]]) -> tuple[float, float, float]:
        if not ts:
            return 0.0, 0.0, 0.0
        w = [t["net"] for t in ts if t["net"] > 0]
        l = [abs(t["net"]) for t in ts if t["net"] <= 0]
        return sum(t["net"] for t in ts), (sum(w) / sum(l) if l else (99.0 if w else 0.0)), (len(w) / len(ts) * 100.0)

    net, pf, wr = _stats(trades)
    is_net, _, _ = _stats([t for t in trades if t["entry_ts"] < mid_ts])
    oos_net, _, _ = _stats([t for t in trades if t["entry_ts"] >= mid_ts])
    ex2 = sorted(trades, key=lambda t: t["net"], reverse=True)[2:] if len(trades) > 2 else []
    ex2_net, ex2_pf, _ = _stats(ex2)
    eq, peak, max_dd = 100.0, 100.0, 0.0
    for t in sorted(trades, key=lambda x: x["exit_ts"]):
        eq += t["net"]
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100.0)
    return {
        "name": name, "n": len(trades), "wr": round(wr, 1),
        "net": round(net, 2), "pf": round(pf, 2), "ex2_pf": round(ex2_pf, 2),
        "is": round(is_net, 2), "oos": round(oos_net, 2), "dd": round(max_dd, 1),
    }


def main() -> None:
    dataset = ensure_dataset(refresh=False)
    regime_map = build_btc_regime_map(dataset["BTC"])

    def fn_donch_kc(bs, ind, i, r):
        return (
            r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i]
            and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i]
            and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            r == "BEAR" or bs[i].c < ind["donch_lo10"][i],
        )

    def fn_turtle(bs, ind, i, r):
        return (
            r == "BULL" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 20.0,
            bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
        )

    def fn_short_pb(bs, ind, i, r):
        return (
            r == "BEAR" and ind["ema21"][i] < ind["ema55"][i] < ind["ema200"][i]
            and bs[i].h >= ind["ema21"][i] and bs[i].c < ind["ema21"][i] and bs[i].c < bs[i].o,
            bs[i].c > ind["ema55"][i] or r == "BULL",
        )

    rows = [
        # CHOP alpha candidates
        simulate_with_chandelier("chop_bb_z_4h", dataset, regime_map, lambda bs, ind, i, r: (
            r == "CHOP" and ind["z20"][i] < -1.8 and ind["rsi14"][i] < 38.0 and bs[i].c > bs[i].o,
            ind["z20"][i] >= 0.0 or r == "BEAR",
        ), sl_pct=0.06, chand_mult=None, max_hold_bars=24),
        simulate_with_chandelier("chop_rsi2_4h", dataset, regime_map, lambda bs, ind, i, r: (
            r == "CHOP" and bs[i].c > ind["ema200"][i] and ind["rsi2"][i] < 10.0,
            bs[i].c > ind["sma5"][i] or r == "BEAR",
        ), sl_pct=0.06, chand_mult=None, max_hold_bars=24),
        simulate_with_chandelier("chop_donch_4h", dataset, regime_map, lambda bs, ind, i, r: (
            r == "CHOP" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 22.0,
            bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
        ), sl_pct=0.06, chand_mult=None, max_hold_bars=36),
        simulate_with_chandelier("paxg_trend_4h_all", dataset, regime_map, lambda bs, ind, i, r: (
            ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["donch_hi20"][i],
            bs[i].c < ind["donch_lo10"][i],
        ), sl_pct=0.04, chand_mult=None, max_hold_bars=96, only_symbols={"PAXG"}),
        # Chandelier comparisons on Donch/KC
        simulate_with_chandelier("donch_kc_FIXED_SL8", dataset, regime_map, fn_donch_kc, sl_pct=0.08, chand_mult=None),
        simulate_with_chandelier("donch_kc_CHAND_2.5ATR", dataset, regime_map, fn_donch_kc, sl_pct=0.08, chand_mult=2.5),
        simulate_with_chandelier("donch_kc_CHAND_3.0ATR", dataset, regime_map, fn_donch_kc, sl_pct=0.08, chand_mult=3.0),
        simulate_with_chandelier("donch_kc_CHAND_3.5ATR", dataset, regime_map, fn_donch_kc, sl_pct=0.08, chand_mult=3.5),
        # Chandelier comparisons on Turtle
        simulate_with_chandelier("turtle_FIXED_SL8", dataset, regime_map, fn_turtle, sl_pct=0.08, chand_mult=None),
        simulate_with_chandelier("turtle_CHAND_2.5ATR", dataset, regime_map, fn_turtle, sl_pct=0.08, chand_mult=2.5),
        simulate_with_chandelier("turtle_CHAND_3.0ATR", dataset, regime_map, fn_turtle, sl_pct=0.08, chand_mult=3.0),
        # Chandelier comparisons on Bear Short
        simulate_with_chandelier("short_pb_FIXED_SL8", dataset, regime_map, fn_short_pb, direction="SHORT", sl_pct=0.08, chand_mult=None, max_hold_bars=36),
        simulate_with_chandelier("short_pb_CHAND_2.5ATR", dataset, regime_map, fn_short_pb, direction="SHORT", sl_pct=0.08, chand_mult=2.5, max_hold_bars=36),
        simulate_with_chandelier("short_pb_CHAND_3.0ATR", dataset, regime_map, fn_short_pb, direction="SHORT", sl_pct=0.08, chand_mult=3.0, max_hold_bars=36),
    ]

    print("| Variant | N | WR% | Net $ | PF | Ex2PF | IS $ | OOS $ | MaxDD% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| `{r['name']}` | {r['n']} | {r['wr']:.1f}% | `${r['net']:+.2f}` | {r['pf']:.2f} | {r['ex2_pf']:.2f} | `${r['is']:+.2f}` | `${r['oos']:+.2f}` | {r['dd']:.1f}% |")
    Path("data/major_lab_v3_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
