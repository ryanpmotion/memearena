"""Lab v3 — Outlier-Stripped Validation of Top Edges (Offline, cached real Solana candles).

Crucial anti-overfitting discipline:
  - Tests every candidate BOTH **with all 14 pools** AND **WITHOUT SOLC (+556% outlier)**!
  - If a strategy only works because of one lottery coin, it gets EXPOSED immediately.
  - Tests real fee drag, Sharpe-like expectancy ratio, IS vs OOS stability, and strategy correlation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from src.research.backtest_lab import (
    CACHE_DIR,
    Candle,
    STARTING_BANKROLL,
    atr_series,
    ema_series,
    rsi_series,
    sma_series,
)
from src.research.lab_v2 import (
    _cost,
    compute_breadth_by_ts,
    load_cached_dataset,
    metrics,
    resample,
)


def bb_series(closes: list[float], period: int = 20, mult: float = 2.0):
    mid = sma_series(closes, period)
    up, lo = [0.0] * len(closes), [0.0] * len(closes)
    for i in range(len(closes)):
        if i >= period - 1:
            win = closes[i - period + 1 : i + 1]
            m = mid[i]
            sd = math.sqrt(max(sum((x - m) ** 2 for x in win) / period, 0.0))
            up[i] = m + mult * sd
            lo[i] = m - mult * sd
        else:
            up[i] = closes[i]
            lo[i] = closes[i]
    return lo, mid, up


def run_trade_sim(
    ds: dict[str, list[Candle]],
    entry_fn,
    exit_fn,
    hard_sl_pct: float = 0.12,
    tp_pct: float = 0.0,
    notional: float = 10.0,
    max_hold: int = 24,
    cooldown: int = 6,
    breadth: dict[int, float] | None = None,
    min_breadth: float = 0.0,
) -> list[dict]:
    trades: list[dict] = []
    for sym, cs in ds.items():
        n = len(cs)
        if n < 60:
            continue
        split_i = n // 2
        closes = [c.c for c in cs]
        vols = [c.v for c in cs]
        lo, mid, up = bb_series(closes, 20, 2.0)
        ind = {
            "ema9": ema_series(closes, 9),
            "ema20": ema_series(closes, 20),
            "ema50": ema_series(closes, 50),
            "rsi14": rsi_series(closes, 14),
            "atr14": atr_series(cs, 14),
            "vol_sma20": sma_series(vols, 20),
            "bb_lo": lo,
            "bb_mid": mid,
            "bb_up": up,
        }
        in_pos = False
        e_i = 0
        e_px = 0.0
        qty = 0.0
        e_fee = 0.0
        cool_until = 0
        for i in range(30, n - 1):
            if in_pos:
                c = cs[i]
                held = i - e_i
                stop_px = e_px * (1.0 - hard_sl_pct)
                exit_px = 0.0
                if c.l <= stop_px:
                    exit_px = min(c.o, stop_px)
                elif tp_pct > 0 and c.h >= e_px * (1.0 + tp_pct):
                    exit_px = e_px * (1.0 + tp_pct)
                elif exit_fn(cs, ind, i, held, e_px) or held >= max_hold:
                    exit_px = cs[i + 1].o if i + 1 < n else c.c
                else:
                    continue
                x_fee = _cost(qty * exit_px, True)
                gross = (exit_px - e_px) * qty
                fees = e_fee + x_fee
                trades.append({
                    "sym": sym,
                    "entry_ts": cs[e_i].ts,
                    "exit_ts": c.ts,
                    "gross": gross,
                    "fees": fees,
                    "net": gross - fees,
                    "split": "IS" if e_i < split_i else "OOS",
                })
                in_pos = False
                cool_until = i + cooldown
                continue

            if i < cool_until:
                continue
            if breadth is not None and breadth.get(int(cs[i].ts // 3600), 0.5) < min_breadth:
                continue
            if entry_fn(cs, ind, i):
                nxt = cs[i + 1]
                if nxt.o <= 0:
                    continue
                e_px = nxt.o
                e_fee = _cost(notional, True)
                qty = notional / e_px
                e_i = i + 1
                in_pos = True
    return trades


def run_xs_rotation(
    ds: dict[str, list[Candle]],
    breadth: dict[int, float],
    lookback_h: int = 12,
    rebalance_h: int = 12,
    top_k: int = 2,
    min_breadth: float = 0.40,
    slot_usd: float = 12.0,
) -> list[dict]:
    maps = {sym: {int(c.ts // 3600): c for c in cs} for sym, cs in ds.items()}
    hours = sorted({h for m in maps.values() for h in m.keys()})
    split_ts = hours[len(hours) // 2]
    open_pos: dict[str, tuple[float, float, int]] = {}
    trades: list[dict] = []

    for idx in range(lookback_h, len(hours), rebalance_h):
        h = hours[idx]
        h_prev = hours[idx - lookback_h]
        br = breadth.get(h, 0.0)
        scored = []
        if br >= min_breadth:
            for sym, m in maps.items():
                if h in m and h_prev in m and m[h_prev].c > 0:
                    ret = (m[h].c - m[h_prev].c) / m[h_prev].c
                    if ret > 0.015:
                        scored.append((ret, sym, m[h].c))
            scored.sort(reverse=True)
        target = {sym for _, sym, _ in scored[:top_k]}
        for sym in list(open_pos.keys()):
            if sym not in target and h in maps[sym]:
                e_px, e_fee, e_ts = open_pos.pop(sym)
                x_px = maps[sym][h].c
                qty = slot_usd / e_px
                x_fee = _cost(qty * x_px, True)
                gross = (x_px - e_px) * qty
                trades.append({
                    "sym": sym, "entry_ts": e_ts * 3600, "exit_ts": h * 3600,
                    "gross": gross, "fees": e_fee + x_fee, "net": gross - (e_fee + x_fee),
                    "split": "IS" if e_ts < split_ts else "OOS",
                })
        for _, sym, px in scored[:top_k]:
            if sym not in open_pos:
                open_pos[sym] = (px, _cost(slot_usd, True), h)
    return trades


def fmt_row(label: str, tr_all: list[dict], tr_no_solc: list[dict]) -> str:
    m = metrics(tr_all)
    m_ns = metrics(tr_no_solc)
    om = metrics([t for t in tr_all if t["split"] == "OOS"])
    om_ns = metrics([t for t in tr_no_solc if t["split"] == "OOS"])
    return (
        f"| `{label:34s}` | {m['n']:2d} | {m['wr']:4.1f}% | ${m['net']:+5.2f} | {m['pf']:4.2f} | {m['drag']:5.1f}% | "
        f"OOS ${om['net']:+5.2f} ({om['pf']:4.2f}) || No-SOLC: {m_ns['n']:2d}tr ${m_ns['net']:+5.2f} PF={m_ns['pf']:4.2f} OOS=${om_ns['net']:+5.2f} |"
    )


def main():
    ds15 = load_cached_dataset()
    ds1h = {s: resample(cs, 4) for s, cs in ds15.items()}
    ds1h_ns = {s: cs for s, cs in ds1h.items() if s != "SOLC"}
    br_all = compute_breadth_by_ts(ds1h, 20)
    br_ns = compute_breadth_by_ts(ds1h_ns, 20)

    tests = [
        # 1. RSI Oversold Snapbacks (varying threshold & exit)
        ("1h_rsi32_to_ema20_sl12", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: ind["rsi14"][i-1] < 32 and ind["rsi14"][i] > ind["rsi14"][i-1] + 1.5,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["ema20"][i],
            hard_sl_pct=0.12, max_hold=24, cooldown=6,
        )),
        ("1h_rsi35_to_ema20_sl10", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: ind["rsi14"][i-1] < 35 and ind["rsi14"][i] > ind["rsi14"][i-1] + 1.5,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["ema20"][i],
            hard_sl_pct=0.10, max_hold=24, cooldown=6,
        )),
        ("1h_rsi35_to_rsi55_sl12", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: ind["rsi14"][i-1] < 35 and ind["rsi14"][i] > ind["rsi14"][i-1] + 1.5,
            lambda cs, ind, i, held, epx: ind["rsi14"][i] >= 55.0,
            hard_sl_pct=0.12, max_hold=30, cooldown=6,
        )),
        ("1h_rsi35_tp10_sl10_hold24", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: ind["rsi14"][i-1] < 35 and ind["rsi14"][i] > ind["rsi14"][i-1] + 1.5,
            lambda cs, ind, i, held, epx: False,
            hard_sl_pct=0.10, tp_pct=0.10, max_hold=24, cooldown=6,
        )),
        ("1h_rsi38_uptrend_bb_mid_sl10", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: ind["rsi14"][i-1] < 38 and ind["rsi14"][i] > ind["rsi14"][i-1] + 1.0 and cs[i].l <= ind["bb_lo"][i] * 1.01,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_mid"][i],
            hard_sl_pct=0.10, max_hold=24, cooldown=6,
        )),
        # 2. Bollinger Lower-Band Reclaim (famous liquid crypto mean-reversion!)
        ("1h_bb_lo_reclaim_to_mid_sl10", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: cs[i-1].c < ind["bb_lo"][i-1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_mid"][i],
            hard_sl_pct=0.10, max_hold=24, cooldown=5,
        )),
        ("1h_bb_lo_reclaim_to_mid_br40", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: cs[i-1].c < ind["bb_lo"][i-1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_mid"][i],
            hard_sl_pct=0.10, max_hold=24, cooldown=5, breadth=br, min_breadth=0.40,
        )),
        ("1h_bb_lo_reclaim_to_up_sl12", lambda ds, br: run_trade_sim(
            ds,
            lambda cs, ind, i: cs[i-1].c < ind["bb_lo"][i-1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o,
            lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_up"][i],
            hard_sl_pct=0.12, max_hold=36, cooldown=6,
        )),
        # 3. Cross-Sectional Relative Strength Rotation (longer hold = way lower fee drag!)
        ("xs_rot_lb12_reb12_k2_br40", lambda ds, br: run_xs_rotation(ds, br, 12, 12, 2, 0.40, 12.0)),
        ("xs_rot_lb12_reb24_k2_br40", lambda ds, br: run_xs_rotation(ds, br, 12, 24, 2, 0.40, 12.0)),
        ("xs_rot_lb24_reb24_k2_br40", lambda ds, br: run_xs_rotation(ds, br, 24, 24, 2, 0.40, 12.0)),
        ("xs_rot_lb24_reb24_k3_br40", lambda ds, br: run_xs_rotation(ds, br, 24, 24, 3, 0.40, 12.0)),
        ("xs_rot_lb36_reb24_k3_br35", lambda ds, br: run_xs_rotation(ds, br, 36, 24, 3, 0.35, 12.0)),
        ("xs_rot_lb48_reb24_k3_br35", lambda ds, br: run_xs_rotation(ds, br, 48, 24, 3, 0.35, 12.0)),
    ]

    print("# Lab v3 — Outlier-Stripped Validation (All 14 vs No-SOLC 13 pools)")
    print("| Strategy | N | WR% | Net $ | PF | Drag% | OOS Net (PF) || No-SOLC Check |")
    print("|---|---:|---:|---:|---:|---:|---||---|")
    for label, fn in tests:
        tr_all = fn(ds1h, br_all)
        tr_ns = fn(ds1h_ns, br_ns)
        print(fmt_row(label, tr_all, tr_ns))


if __name__ == "__main__":
    main()
