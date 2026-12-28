"""Lab v4 — Empirical Test of Online Solana Memecoin Guide Ideas vs Arena v6.

Tests on the EXACT same cached 14 liquid Solana pools (Raydium/Orca/Meteora,
~10.5 days of real 15m candles resampled to 1h + 15m check) with realistic DEX fees
(0.25% swap + 0.20% slippage + $0.01 gas per leg) and conservative SL-first fills:

  1. Baseline Arena v6 strategies (rsi_swing, bb_reclaim)
  2. Guide Idea A: 10-20% pullback entries on runners/uptrends (Sec. 5)
  3. Guide Idea B: Pure exit A/B test on IDENTICAL entries:
     - Current v6 full-swing exit (RSI>=55 / BB_up, SL -12%)
     - Current MemeArena default scale-out (50%@+40%, BE@+22%, trail, 50%@2x)
     - Guide ladder (25%@2x, 25%@3x, 25%@4x, 25% moonbag trail)
     - Realistic scaled ladder (25%@+50%, 25%@2x, 25%@3x, 25% moonbag trail)

Anti-overfitting: every test reports BOTH All 14 pools AND No-SOLC (13 pools).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.research.backtest_lab import (
    Candle,
    atr_series,
    ema_series,
    rsi_series,
    sma_series,
)
from src.research.lab_v2 import _cost, load_cached_dataset, metrics, resample
from src.research.lab_v3 import bb_series, fmt_row, run_trade_sim


@dataclass
class Tranche:
    frac: float
    trigger_pct: float  # e.g. 1.00 for 2x (+100%)


def run_scaled_sim(
    ds: dict[str, list[Candle]],
    entry_fn: Callable,
    exit_fn: Callable | None = None,
    hard_sl_pct: float = 0.12,
    tranches: list[Tranche] | None = None,
    be_trigger_pct: float | None = None,
    be_lock_pct: float = 0.03,
    trail_trigger_pct: float | None = None,
    trail_dist_pct: float = 0.16,
    notional: float = 10.0,
    max_hold: int = 36,
    cooldown: int = 6,
) -> list[dict]:
    """Conservative bar-by-bar simulator supporting partial scale-out tranches."""
    trades: list[dict] = []
    tranches = tranches or []

    for sym, cs in ds.items():
        n = len(cs)
        if n < 60:
            continue
        split_i = n // 2
        closes = [c.c for c in cs]
        highs = [c.h for c in cs]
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
            "high24": [max(highs[max(0, j - 24) : j + 1]) for j in range(n)],
            "high36": [max(highs[max(0, j - 36) : j + 1]) for j in range(n)],
        }

        in_pos = False
        e_i = 0
        e_px = 0.0
        peak_px = 0.0
        qty_total = 0.0
        qty_rem = 0.0
        e_fee = 0.0
        realized_gross = 0.0
        realized_x_fee = 0.0
        taken: set[int] = set()
        stop_px = 0.0
        cool_until = 0

        for i in range(30, n - 1):
            if in_pos:
                c = cs[i]
                held = i - e_i

                # Conservative SL-first check against current stop
                if c.l <= stop_px:
                    exit_px = min(c.o, stop_px)
                    realized_gross += (exit_px - e_px) * qty_rem
                    realized_x_fee += _cost(qty_rem * exit_px, True)
                    trades.append({
                        "sym": sym,
                        "entry_ts": cs[e_i].ts,
                        "exit_ts": c.ts,
                        "gross": realized_gross,
                        "fees": e_fee + realized_x_fee,
                        "net": realized_gross - (e_fee + realized_x_fee),
                        "split": "IS" if e_i < split_i else "OOS",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                    continue

                # Process partial take-profit tranches on candle high
                for idx, tr in enumerate(tranches):
                    if idx in taken or qty_rem <= 1e-12:
                        continue
                    target_px = e_px * (1.0 + tr.trigger_pct)
                    if c.h >= target_px:
                        sell_qty = min(qty_rem, qty_total * tr.frac)
                        realized_gross += (target_px - e_px) * sell_qty
                        realized_x_fee += _cost(sell_qty * target_px, True)
                        qty_rem -= sell_qty
                        taken.add(idx)

                if qty_rem <= 1e-12:
                    trades.append({
                        "sym": sym,
                        "entry_ts": cs[e_i].ts,
                        "exit_ts": c.ts,
                        "gross": realized_gross,
                        "fees": e_fee + realized_x_fee,
                        "net": realized_gross - (e_fee + realized_x_fee),
                        "split": "IS" if e_i < split_i else "OOS",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                    continue

                # Update peak & dynamic stops for next bar (no lookahead)
                if c.h > peak_px:
                    peak_px = c.h
                gain_pct = (peak_px - e_px) / e_px
                if be_trigger_pct is not None and gain_pct >= be_trigger_pct:
                    stop_px = max(stop_px, e_px * (1.0 + be_lock_pct))
                if trail_trigger_pct is not None and gain_pct >= trail_trigger_pct:
                    stop_px = max(stop_px, peak_px * (1.0 - trail_dist_pct))

                # Signal exit or max hold
                should_exit = (exit_fn is not None and exit_fn(cs, ind, i, held, e_px)) or held >= max_hold
                if should_exit:
                    exit_px = cs[i + 1].o if i + 1 < n else c.c
                    realized_gross += (exit_px - e_px) * qty_rem
                    realized_x_fee += _cost(qty_rem * exit_px, True)
                    trades.append({
                        "sym": sym,
                        "entry_ts": cs[e_i].ts,
                        "exit_ts": c.ts,
                        "gross": realized_gross,
                        "fees": e_fee + realized_x_fee,
                        "net": realized_gross - (e_fee + realized_x_fee),
                        "split": "IS" if e_i < split_i else "OOS",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                continue

            if i < cool_until:
                continue
            if entry_fn(cs, ind, i):
                nxt = cs[i + 1]
                if nxt.o <= 0:
                    continue
                e_px = nxt.o
                peak_px = nxt.o
                stop_px = e_px * (1.0 - hard_sl_pct)
                e_fee = _cost(notional, True)
                qty_total = notional / e_px
                qty_rem = qty_total
                realized_gross = 0.0
                realized_x_fee = 0.0
                taken = set()
                e_i = i + 1
                in_pos = True

    return trades


def _pullback_pct(cs: list[Candle], ind: dict, i: int, key: str = "high24") -> float:
    hi = ind[key][i - 1]
    if hi <= 0:
        return 0.0
    return (cs[i].c - hi) / hi  # negative means below recent high


def main() -> None:
    ds15 = load_cached_dataset()
    ds1h = {s: resample(cs, 4) for s, cs in ds15.items()}
    ds1h_ns = {s: cs for s, cs in ds1h.items() if s != "SOLC"}
    ds15_ns = {s: cs for s, cs in ds15.items() if s != "SOLC"}

    # Core entry signals
    def rsi_entry(cs, ind, i):
        return ind["rsi14"][i - 1] < 35 and ind["rsi14"][i] > ind["rsi14"][i - 1] + 1.5

    def bb_entry(cs, ind, i):
        return cs[i - 1].c < ind["bb_lo"][i - 1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o

    def pb_trend_ema50(cs, ind, i):
        pb = _pullback_pct(cs, ind, i, "high24")
        return (
            -0.20 <= pb <= -0.10
            and cs[i].c > ind["ema50"][i]
            and cs[i].c > cs[i].o
            and cs[i].v >= 0.8 * ind["vol_sma20"][i]
        )

    def pb_runner24h(cs, ind, i):
        if i < 24 or cs[i - 24].c <= 0:
            return False
        ret24 = (ind["high24"][i - 1] - cs[i - 24].c) / cs[i - 24].c
        pb = _pullback_pct(cs, ind, i, "high24")
        return (
            ret24 >= 0.15
            and -0.20 <= pb <= -0.10
            and cs[i].c > cs[i].o
            and cs[i].v >= 0.8 * ind["vol_sma20"][i]
        )

    def pb_reclaim_any(cs, ind, i):
        pb = _pullback_pct(cs, ind, i, "high24")
        return (
            -0.20 <= pb <= -0.10
            and cs[i].c > cs[i].o
            and cs[i].c > cs[i - 1].c
            and cs[i].v >= 0.9 * ind["vol_sma20"][i]
        )

    def pb_reclaim_15m(cs, ind, i):
        # 15m bars: 96 bars = 24h
        hi = max(c.h for c in cs[max(0, i - 96) : i])
        if hi <= 0:
            return False
        pb = (cs[i].c - hi) / hi
        ret24 = (hi - cs[max(0, i - 96)].c) / max(cs[max(0, i - 96)].c, 1e-12)
        return (
            ret24 >= 0.15
            and -0.20 <= pb <= -0.10
            and cs[i].c > cs[i].o
            and cs[i].v >= 1.0 * ind["vol_sma20"][i]
        )

    # Exit definitions
    rsi_exit = lambda cs, ind, i, held, epx: ind["rsi14"][i] >= 55.0
    bb_exit = lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_up"][i]

    arena_default_tranches = [Tranche(0.50, 0.40), Tranche(0.50, 1.00)]
    guide_234_tranches = [Tranche(0.25, 1.00), Tranche(0.25, 2.00), Tranche(0.25, 3.00)]
    realistic_ladder_tranches = [Tranche(0.25, 0.50), Tranche(0.25, 1.00), Tranche(0.25, 2.00)]

    print("# Lab v4 — Guide Strategy Ideas vs Arena v6 (14 Real Solana Pools, ~10.5d)")
    print()
    print("## Part 1: Guide 10-20% Pullback Entry vs Arena v6 Baselines")
    print("| Strategy | N | WR% | Net $ | PF | Drag% | OOS Net (PF) || No-SOLC Check |")
    print("|---|---:|---:|---:|---:|---:|---||---|")

    part1 = [
        ("v6_rsi35_to_rsi55_sl12", ds1h, ds1h_ns, lambda ds: run_trade_sim(ds, rsi_entry, rsi_exit, hard_sl_pct=0.12, max_hold=30, cooldown=6)),
        ("v6_bb_reclaim_to_up_sl12", ds1h, ds1h_ns, lambda ds: run_trade_sim(ds, bb_entry, bb_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_ema50_to_rsi55", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_trend_ema50, rsi_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_ema50_to_bbup", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_trend_ema50, bb_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_ema50_trail_16", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_trend_ema50, hard_sl_pct=0.12, trail_trigger_pct=0.20, trail_dist_pct=0.16, max_hold=48, cooldown=6)),
        ("pb10_20_runner24h_bbup", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_runner24h, bb_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_runner24h_ladder234", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_runner24h, hard_sl_pct=0.12, tranches=guide_234_tranches, trail_trigger_pct=0.28, trail_dist_pct=0.16, max_hold=48, cooldown=6)),
        ("pb10_20_any_reclaim_rsi55", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_reclaim_any, rsi_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_any_reclaim_bbup", ds1h, ds1h_ns, lambda ds: run_scaled_sim(ds, pb_reclaim_any, bb_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("pb10_20_15m_runner_trail", ds15, ds15_ns, lambda ds: run_scaled_sim(ds, pb_reclaim_15m, hard_sl_pct=0.12, trail_trigger_pct=0.20, trail_dist_pct=0.16, max_hold=96, cooldown=12)),
    ]
    for label, d_all, d_ns, fn in part1:
        print(fmt_row(label, fn(d_all), fn(d_ns)))

    print()
    print("## Part 2: Pure Exit A/B Test (Identical Entries, Different Scale-Out Rules)")
    print("| Entry + Exit Profile | N | WR% | Net $ | PF | Drag% | OOS Net (PF) || No-SOLC Check |")
    print("|---|---:|---:|---:|---:|---:|---||---|")

    part2 = [
        # RSI swing entries
        ("rsi_swing + v6_rsi55_exit", lambda ds: run_scaled_sim(ds, rsi_entry, rsi_exit, hard_sl_pct=0.12, max_hold=30, cooldown=6)),
        ("rsi_swing + arena_40_100_be_tr", lambda ds: run_scaled_sim(ds, rsi_entry, hard_sl_pct=0.12, tranches=arena_default_tranches, be_trigger_pct=0.22, be_lock_pct=0.03, trail_trigger_pct=0.28, trail_dist_pct=0.16, max_hold=36, cooldown=6)),
        ("rsi_swing + guide_2x_3x_4x", lambda ds: run_scaled_sim(ds, rsi_entry, hard_sl_pct=0.12, tranches=guide_234_tranches, trail_trigger_pct=0.28, trail_dist_pct=0.20, max_hold=48, cooldown=6)),
        ("rsi_swing + ladder_50_100_200", lambda ds: run_scaled_sim(ds, rsi_entry, hard_sl_pct=0.12, tranches=realistic_ladder_tranches, trail_trigger_pct=0.28, trail_dist_pct=0.16, max_hold=48, cooldown=6)),
        # BB reclaim entries
        ("bb_reclaim + v6_bb_up_exit", lambda ds: run_scaled_sim(ds, bb_entry, bb_exit, hard_sl_pct=0.12, max_hold=36, cooldown=6)),
        ("bb_reclaim + arena_40_100_be_tr", lambda ds: run_scaled_sim(ds, bb_entry, hard_sl_pct=0.12, tranches=arena_default_tranches, be_trigger_pct=0.22, be_lock_pct=0.03, trail_trigger_pct=0.28, trail_dist_pct=0.16, max_hold=36, cooldown=6)),
        ("bb_reclaim + guide_2x_3x_4x", lambda ds: run_scaled_sim(ds, bb_entry, hard_sl_pct=0.12, tranches=guide_234_tranches, trail_trigger_pct=0.28, trail_dist_pct=0.20, max_hold=48, cooldown=6)),
        ("bb_reclaim + ladder_50_100_200", lambda ds: run_scaled_sim(ds, bb_entry, hard_sl_pct=0.12, tranches=realistic_ladder_tranches, trail_trigger_pct=0.28, trail_dist_pct=0.16, max_hold=48, cooldown=6)),
    ]
    for label, fn in part2:
        print(fmt_row(label, fn(ds1h), fn(ds1h_ns)))


if __name__ == "__main__":
    main()
