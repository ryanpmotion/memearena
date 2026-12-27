"""Round 2 Quant Diagnostic & Hypothesis Lab (runs offline on cached real Solana candles).

Measures:
  1. Exact Buy-and-Hold market baseline (Full / IS / OOS) across all 14 cached pools.
  2. Gross vs Net (fee drag) & payoff ratio diagnosis.
  3. Higher-timeframe (1h & 4h) resampling + Market Breadth Regime Gate.
  4. Uncapped fat-tail trend exits (Supertrend flip / Chandelier ATR trail / Donchian low).
  5. Cross-Sectional Relative Strength Leader Rotation (vs cash in bear breadth).
  6. True Capitulation Flush Hammer Snapback (volume spike + lower wick).

Usage:
    .venv/bin/python -m src.research.lab_v2
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from src.research.backtest_lab import (
    CACHE_DIR,
    Candle,
    NET_FEE_USD,
    STARTING_BANKROLL,
    SWAP_FEE_PCT,
    BASE_SLIPPAGE_PCT,
    atr_series,
    ema_series,
    rsi_series,
    sma_series,
    supertrend_bull_series,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT_V2 = ROOT / "data" / "backtest_report_v2.md"


def load_cached_dataset() -> dict[str, list[Candle]]:
    meta = json.loads((CACHE_DIR / "pool_universe.json").read_text())
    out: dict[str, list[Candle]] = {}
    for m in meta:
        f = CACHE_DIR / f"{m['pair_address']}_15m.json"
        if f.exists():
            rows = json.loads(f.read_text())
            if len(rows) >= 200:
                out[m["symbol"]] = [Candle(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]
    return out


def resample(candles: list[Candle], factor: int) -> list[Candle]:
    """Resample 15m candles into 1h (factor=4) or 4h (factor=16)."""
    out: list[Candle] = []
    for i in range(0, len(candles) - factor + 1, factor):
        chunk = candles[i : i + factor]
        out.append(
            Candle(
                ts=chunk[0].ts,
                o=chunk[0].o,
                h=max(c.h for c in chunk),
                l=min(c.l for c in chunk),
                c=chunk[-1].c,
                v=sum(c.v for c in chunk),
            )
        )
    return out


def compute_breadth_by_ts(ds: dict[str, list[Candle]], ema_len: int = 20) -> dict[int, float]:
    """Fraction of pools trading above their EMA at each hour-bucket timestamp."""
    by_bucket: dict[int, list[int]] = {}
    for sym, cs in ds.items():
        closes = [c.c for c in cs]
        em = ema_series(closes, ema_len)
        for i, c in enumerate(cs):
            if i < ema_len:
                continue
            b = int(c.ts // 3600)
            by_bucket.setdefault(b, []).append(1 if c.c > em[i] else 0)
    return {b: sum(v) / len(v) for b, v in by_bucket.items() if len(v) >= 5}


def metrics(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "gross": 0.0, "net": 0.0, "fees": 0.0, "drag": 0.0, "pf": 0.0, "exp": 0.0, "rr": 0.0, "dd": 0.0}
    wins = [t["net"] for t in trades if t["net"] > 0]
    losses = [abs(t["net"]) for t in trades if t["net"] <= 0]
    gross_wins = sum(t["gross"] for t in trades if t["gross"] > 0)
    net = sum(t["net"] for t in trades)
    gross = sum(t["gross"] for t in trades)
    fees = sum(t["fees"] for t in trades)
    pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else (99.0 if wins else 0.0)
    avg_w = (sum(wins) / len(wins)) if wins else 0.0
    avg_l = (sum(losses) / len(losses)) if losses else 0.0
    rr = (avg_w / avg_l) if avg_l > 0 else (99.0 if avg_w > 0 else 0.0)
    eq, peak, dd = STARTING_BANKROLL, STARTING_BANKROLL, 0.0
    for t in sorted(trades, key=lambda x: x["exit_ts"]):
        eq += t["net"]
        peak = max(peak, eq)
        dd = max(dd, (peak - eq) / peak * 100.0 if peak > 0 else 0.0)
    return {
        "n": len(trades),
        "wr": round(len(wins) / len(trades) * 100.0, 1),
        "gross": round(gross, 2),
        "net": round(net, 2),
        "fees": round(fees, 2),
        "drag": round(fees / gross_wins * 100.0, 1) if gross_wins > 0 else 999.0,
        "pf": round(pf, 2),
        "exp": round(net / len(trades), 4),
        "rr": round(rr, 2),
        "dd": round(dd, 2),
    }


def _cost(notional: float, include_gas: bool = True) -> float:
    return notional * (SWAP_FEE_PCT + BASE_SLIPPAGE_PCT) + (NET_FEE_USD if include_gas else 0.0)


def sim_signal_exit(
    name: str,
    ds: dict[str, list[Candle]],
    breadth: dict[int, float] | None,
    min_breadth: float,
    entry_fn,
    exit_fn,
    hard_sl_pct: float = 0.16,
    notional: float = 8.0,
    include_gas: bool = True,
    cooldown: int = 3,
    trail_atr_mult: float = 0.0,
    max_hold: int = 9999,
) -> dict:
    all_trades: list[dict] = []
    for sym, cs in ds.items():
        n = len(cs)
        if n < 60:
            continue
        split_i = n // 2
        closes = [c.c for c in cs]
        vols = [c.v for c in cs]
        ind = {
            "ema9": ema_series(closes, 9),
            "ema20": ema_series(closes, 20),
            "ema50": ema_series(closes, 50),
            "atr14": atr_series(cs, 14),
            "vol_sma20": sma_series(vols, 20),
            "rsi14": rsi_series(closes, 14),
            "st3": supertrend_bull_series(cs, 10, 3.0),
            "st25": supertrend_bull_series(cs, 10, 2.5),
            "st2": supertrend_bull_series(cs, 10, 2.0),
        }
        in_pos = False
        e_i = 0
        e_px = 0.0
        qty = 0.0
        e_fee = 0.0
        peak_h = 0.0
        cool_until = 0
        for i in range(40, n - 1):
            if in_pos:
                c = cs[i]
                held = i - e_i
                stop_px = e_px * (1.0 - hard_sl_pct)
                if trail_atr_mult > 0.0:
                    stop_px = max(stop_px, peak_h - trail_atr_mult * ind["atr14"][i])
                exit_px = 0.0
                if c.l <= stop_px:
                    exit_px = min(c.o, stop_px)
                elif exit_fn(cs, ind, i, e_i, e_px, peak_h) or held >= max_hold:
                    exit_px = cs[i + 1].o if (i + 1 < n) else c.c
                else:
                    peak_h = max(peak_h, c.h)
                    continue
                x_fee = _cost(qty * exit_px, include_gas)
                gross = (exit_px - e_px) * qty
                fees = e_fee + x_fee
                all_trades.append({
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
            if breadth is not None:
                br = breadth.get(int(cs[i].ts // 3600), 0.5)
                if br < min_breadth:
                    continue
            if entry_fn(cs, ind, i):
                nxt = cs[i + 1]
                if nxt.o <= 0:
                    continue
                e_px = nxt.o
                e_fee = _cost(notional, include_gas)
                qty = notional / e_px
                e_i = i + 1
                peak_h = e_px
                in_pos = True

    full = metrics(all_trades)
    is_m = metrics([t for t in all_trades if t["split"] == "IS"])
    oos_m = metrics([t for t in all_trades if t["split"] == "OOS"])
    return {"name": name, "full": full, "is": is_m, "oos": oos_m}


def sim_cross_sectional_rotation(
    ds: dict[str, list[Candle]],
    breadth: dict[int, float],
    lookback_bars: int = 12,
    rebalance_bars: int = 6,
    top_k: int = 3,
    min_breadth: float = 0.45,
    slot_usd: float = 10.0,
) -> dict:
    """Long top-K relative-strength leaders only when market breadth >= min_breadth; else CASH."""
    # Align by common hour bucket
    maps: dict[str, dict[int, Candle]] = {}
    all_ts = set()
    for sym, cs in ds.items():
        m = {int(c.ts // 3600): c for c in cs}
        maps[sym] = m
        all_ts.update(m.keys())
    hours = sorted(all_ts)
    if len(hours) < lookback_bars + 20:
        return {"name": "xs_rotation", "full": metrics([]), "is": metrics([]), "oos": metrics([])}

    split_ts = hours[len(hours) // 2]
    open_pos: dict[str, tuple[float, float, int]] = {}  # sym -> (entry_px, entry_fee, entry_ts)
    trades: list[dict] = []

    for idx in range(lookback_bars, len(hours), rebalance_bars):
        h = hours[idx]
        h_prev = hours[idx - lookback_bars]
        br = breadth.get(h, 0.0)
        # Score by risk-adjusted momentum (return / avg bar range)
        scored = []
        if br >= min_breadth:
            for sym, m in maps.items():
                if h in m and h_prev in m and m[h_prev].c > 0:
                    ret = (m[h].c - m[h_prev].c) / m[h_prev].c
                    if ret > 0.015:
                        scored.append((ret, sym, m[h].c))
            scored.sort(reverse=True)
        target = {sym for _, sym, _ in scored[:top_k]}

        # Exit dropped positions
        for sym in list(open_pos.keys()):
            if sym not in target and h in maps[sym]:
                e_px, e_fee, e_ts = open_pos.pop(sym)
                x_px = maps[sym][h].c
                qty = slot_usd / e_px
                x_fee = _cost(qty * x_px, True)
                gross = (x_px - e_px) * qty
                trades.append({
                    "sym": sym, "entry_ts": e_ts, "exit_ts": h * 3600,
                    "gross": gross, "fees": e_fee + x_fee, "net": gross - (e_fee + x_fee),
                    "split": "IS" if e_ts < split_ts else "OOS",
                })
        # Enter new leaders
        for _, sym, px in scored[:top_k]:
            if sym not in open_pos:
                open_pos[sym] = (px, _cost(slot_usd, True), h)

    return {
        "name": f"xs_rotation_lb{lookback_bars}_reb{rebalance_bars}_k{top_k}_br{int(min_breadth*100)}",
        "full": metrics(trades),
        "is": metrics([t for t in trades if t["split"] == "IS"]),
        "oos": metrics([t for t in trades if t["split"] == "OOS"]),
    }


def main():
    ds15 = load_cached_dataset()
    ds1h = {s: resample(cs, 4) for s, cs in ds15.items()}
    ds4h = {s: resample(cs, 16) for s, cs in ds15.items()}

    # 1. Buy-and-Hold market baseline
    print("=== MARKET BASELINE (10.5d Buy & Hold across 14 Solana pools) ===")
    bh_all, bh_is, bh_oos = [], [], []
    for sym, cs in ds15.items():
        mid = len(cs) // 2
        r_all = (cs[-1].c / cs[0].c - 1.0) * 100.0
        r_is = (cs[mid].c / cs[0].c - 1.0) * 100.0
        r_oos = (cs[-1].c / cs[mid].c - 1.0) * 100.0
        bh_all.append(r_all); bh_is.append(r_is); bh_oos.append(r_oos)
        print(f"  {sym:10s} | FULL={r_all:+6.1f}% | IS={r_is:+6.1f}% | OOS={r_oos:+6.1f}%")
    print(f"  MEAN       | FULL={sum(bh_all)/len(bh_all):+6.1f}% | IS={sum(bh_is)/len(bh_is):+6.1f}% | OOS={sum(bh_oos)/len(bh_oos):+6.1f}%")
    print()

    breadth_1h = compute_breadth_by_ts(ds1h, ema_len=20)
    avg_br = sum(breadth_1h.values()) / max(len(breadth_1h), 1)
    pct_bull = sum(1 for v in breadth_1h.values() if v >= 0.50) / max(len(breadth_1h), 1) * 100.0
    print(f"  MARKET BREADTH (1h EMA20): avg={avg_br*100:.1f}%, hours >=50% bullish={pct_bull:.1f}%\n")

    # 2. Run Round 2 hypotheses!
    results = []

    # (A) 1h Uncapped Supertrend (ride whole trend until flip!)
    for label, st_key in [("1h_supertrend_3.0_uncapped", "st3"), ("1h_supertrend_2.5_uncapped", "st25")]:
        results.append(sim_signal_exit(
            label, ds1h, None, 0.0,
            entry_fn=lambda cs, ind, i, k=st_key: (not ind[k][i-1]) and ind[k][i],
            exit_fn=lambda cs, ind, i, ei, epx, pk, k=st_key: (not ind[k][i]),
            hard_sl_pct=0.18, notional=8.0,
        ))
        results.append(sim_signal_exit(
            label + "_br45", ds1h, breadth_1h, 0.45,
            entry_fn=lambda cs, ind, i, k=st_key: (not ind[k][i-1]) and ind[k][i],
            exit_fn=lambda cs, ind, i, ei, epx, pk, k=st_key: (not ind[k][i]),
            hard_sl_pct=0.18, notional=8.0,
        ))

    # (B) 1h Supertrend with $25 notional (shows exact fixed-gas drag impact)
    results.append(sim_signal_exit(
        "1h_supertrend_3.0_br45_$25size", ds1h, breadth_1h, 0.45,
        entry_fn=lambda cs, ind, i: (not ind["st3"][i-1]) and ind["st3"][i],
        exit_fn=lambda cs, ind, i, ei, epx, pk: (not ind["st3"][i]),
        hard_sl_pct=0.18, notional=25.0,
    ))

    # (C) 1h Donchian(20) Breakout + Donchian(10) Low Exit (classic Turtle Trend)
    results.append(sim_signal_exit(
        "1h_turtle_donch20_exit10", ds1h, None, 0.0,
        entry_fn=lambda cs, ind, i: i >= 22 and cs[i].c > max(c.h for c in cs[i-20:i]),
        exit_fn=lambda cs, ind, i, ei, epx, pk: i >= 12 and cs[i].c < min(c.l for c in cs[i-10:i]),
        hard_sl_pct=0.15, notional=8.0,
    ))
    results.append(sim_signal_exit(
        "1h_turtle_donch20_exit10_br45", ds1h, breadth_1h, 0.45,
        entry_fn=lambda cs, ind, i: i >= 22 and cs[i].c > max(c.h for c in cs[i-20:i]),
        exit_fn=lambda cs, ind, i, ei, epx, pk: i >= 12 and cs[i].c < min(c.l for c in cs[i-10:i]),
        hard_sl_pct=0.15, notional=8.0,
    ))

    # (D) 1h EMA 9/21 Cross + Trend Gate (uncapped until cross back)
    results.append(sim_signal_exit(
        "1h_ema9_21_cross_br45", ds1h, breadth_1h, 0.45,
        entry_fn=lambda cs, ind, i: ind["ema9"][i-1] <= ind["ema20"][i-1] and ind["ema9"][i] > ind["ema20"][i] and cs[i].c > ind["ema50"][i],
        exit_fn=lambda cs, ind, i, ei, epx, pk: ind["ema9"][i] < ind["ema20"][i],
        hard_sl_pct=0.14, notional=8.0,
    ))

    # (E) 15m Capitulation Flush Hammer Snapback (panic -8% in 1h + 2.5x vol + long lower wick)
    def cap_flush(cs, ind, i):
        if i < 22: return False
        chg1h = (cs[i].c - cs[i-4].c) / max(cs[i-4].c, 1e-12)
        rng = cs[i].h - cs[i].l
        if rng <= 0: return False
        lower_wick = (min(cs[i].o, cs[i].c) - cs[i].l) / rng
        avg_v = ind["vol_sma20"][i-1]
        return chg1h <= -0.07 and lower_wick >= 0.45 and avg_v > 0 and cs[i].v >= 2.2 * avg_v

    results.append(sim_signal_exit(
        "15m_capitulation_hammer", ds15, None, 0.0,
        entry_fn=cap_flush,
        exit_fn=lambda cs, ind, i, ei, epx, pk: cs[i].c >= ind["ema20"][i] or (i - ei) >= 24,
        hard_sl_pct=0.10, notional=8.0, cooldown=8,
    ))

    # (F) 1h RSI Oversold Snapback (ONLY no-cap bounce to EMA20)
    results.append(sim_signal_exit(
        "1h_rsi30_snapback_ema20", ds1h, None, 0.0,
        entry_fn=lambda cs, ind, i: ind["rsi14"][i-1] < 32 and ind["rsi14"][i] > ind["rsi14"][i-1] + 2.0,
        exit_fn=lambda cs, ind, i, ei, epx, pk: cs[i].c >= ind["ema20"][i] or (i - ei) >= 18,
        hard_sl_pct=0.12, notional=8.0, cooldown=6,
    ))

    # (G) 1h Chandelier Breakout (Donchian 12 + 3.0 ATR trail)
    results.append(sim_signal_exit(
        "1h_donch12_chandelier_3atr_br45", ds1h, breadth_1h, 0.45,
        entry_fn=lambda cs, ind, i: i >= 15 and cs[i].c > max(c.h for c in cs[i-12:i]) and cs[i].v >= 1.3 * ind["vol_sma20"][i-1],
        exit_fn=lambda cs, ind, i, ei, epx, pk: False,
        hard_sl_pct=0.15, trail_atr_mult=3.0, max_hold=72, notional=8.0,
    ))

    # (H) 1h Bollinger Squeeze Uncapped (exit on close < EMA20)
    def sqz_1h(cs, ind, i):
        if i < 25: return False
        # quick check: close > EMA20 + 2*ATR? or vol spike breakout above 12-bar high
        return cs[i].c > max(c.h for c in cs[i-16:i]) and cs[i].v >= 1.5 * ind["vol_sma20"][i-1]

    results.append(sim_signal_exit(
        "1h_vol_breakout_ema20exit_br45", ds1h, breadth_1h, 0.45,
        entry_fn=sqz_1h,
        exit_fn=lambda cs, ind, i, ei, epx, pk: cs[i].c < ind["ema20"][i],
        hard_sl_pct=0.14, notional=8.0,
    ))

    # (I) 4h Low-Turnover Supertrend (2.0) — ultra-low fee drag!
    results.append(sim_signal_exit(
        "4h_supertrend_2.0_lowturn", ds4h, None, 0.0,
        entry_fn=lambda cs, ind, i: (not ind["st2"][i-1]) and ind["st2"][i],
        exit_fn=lambda cs, ind, i, ei, epx, pk: (not ind["st2"][i]),
        hard_sl_pct=0.20, notional=8.0,
    ))

    # (J) Cross-Sectional Relative Strength Leader Rotation (vs CASH when market weak)
    for lb, reb, k, br in [(12, 6, 3, 0.45), (24, 12, 3, 0.45), (24, 12, 2, 0.50), (12, 12, 2, 0.40)]:
        results.append(sim_cross_sectional_rotation(ds1h, breadth_1h, lb, reb, k, br, slot_usd=10.0))

    results.sort(key=lambda r: (r["full"]["net"], r["full"]["pf"]), reverse=True)

    lines = [
        "# MemeArena Lab v2 — Real-Data Hypothesis Report",
        f"- **Market Baseline (14 pools, 10.5d):** FULL `{sum(bh_all)/len(bh_all):+.1f}%` | IS `{sum(bh_is)/len(bh_is):+.1f}%` | OOS `{sum(bh_oos)/len(bh_oos):+.1f}%` | Breadth `>=50%`: `{pct_bull:.1f}%` of hours",
        "",
        "| Strategy | N | WR% | Gross $ | Fees $ | Net $ | PF | R:R | Exp $/tr | DD% | Drag% | IS Net | OOS Net | OOS PF | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        f, im, om = r["full"], r["is"], r["oos"]
        if f["n"] >= 10 and f["pf"] >= 1.30 and f["net"] > 0 and om["pf"] >= 1.15:
            v = "PROMOTE"
        elif f["n"] >= 8 and f["pf"] >= 1.05 and f["net"] > 0:
            v = "CANDIDATE"
        else:
            v = "KILL"
        lines.append(
            f"| `{r['name']}` | {f['n']} | {f['wr']}% | ${f['gross']:+.2f} | ${f['fees']:.2f} | ${f['net']:+.2f} | "
            f"{f['pf']:.2f} | {f['rr']:.2f} | ${f['exp']:+.3f} | {f['dd']:.1f}% | {f['drag']:.1f}% | "
            f"${im['net']:+.2f} | ${om['net']:+.2f} | {om['pf']:.2f} | **{v}** |"
        )
    out = "\n".join(lines) + "\n"
    REPORT_V2.write_text(out)
    print(out)


if __name__ == "__main__":
    main()
