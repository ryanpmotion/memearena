"""Lab v7 — Multi-Regime 208-Day Walk-Forward Quant Tournament.

Tests 11+ systematic algorithms (8 newly researched Freqtrade/CTA/quant models
+ 3 current MemeArena live strategies) across **~200 days of real 1h OHLCV data**
spanning Bull / Chop / Bear regimes on Solana majors & meme coins.

Strict scientific discipline:
  - Realistic Solana DEX fees: 0.25% swap + 0.20% slippage + $0.01 gas PER LEG
  - Strict no-lookahead: signal on bar i close -> fill at open[i+1]
  - Conservative SL-first intra-bar fills
  - Reported across: FULL, IS (first 50%), OOS (last 50%), EX-TOP-2 outliers
  - Split by SOL macro regime: BULL / CHOP / BEAR
  - Computes honest %/day, Max DD%, Fee Drag%, PF, Expectancy, and capital for $10-$20/day
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

HISTORY_DIR = Path("data/ohlcv_1h_history")
NOTIONAL = 8.0
SWAP_FEE = 0.0025
SLIPPAGE = 0.0020
GAS_USD = 0.01


@dataclass
class Bar:
    ts: int
    o: float
    h: float
    l: float
    c: float
    v: float


def leg_cost(usd: float) -> float:
    return usd * (SWAP_FEE + SLIPPAGE) + GAS_USD


def load_history() -> dict[str, list[Bar]]:
    out: dict[str, list[Bar]] = {}
    for p in sorted(HISTORY_DIR.glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        bars = [Bar(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in raw.get("bars") or []]
        if len(bars) >= 500:
            out[raw["symbol"]] = bars
    return out


def resample_4h(bars: list[Bar]) -> list[Bar]:
    # Align to UTC 4h boundaries so cross-asset bars stay synchronized
    buckets: dict[int, list[Bar]] = {}
    for b in bars:
        key = (b.ts // 14400) * 14400
        buckets.setdefault(key, []).append(b)
    res: list[Bar] = []
    for key in sorted(buckets):
        grp = buckets[key]
        if len(grp) == 4:
            res.append(Bar(key, grp[0].o, max(x.h for x in grp), min(x.l for x in grp), grp[-1].c, sum(x.v for x in grp)))
    return res


def sma(arr: list[float], p: int) -> list[float]:
    n = len(arr)
    out = [arr[0]] * n if n else []
    s = 0.0
    for i, x in enumerate(arr):
        s += x
        if i >= p:
            s -= arr[i - p]
            out[i] = s / p
        else:
            out[i] = s / (i + 1)
    return out


def ema(arr: list[float], p: int) -> list[float]:
    n = len(arr)
    if not n:
        return []
    out = [arr[0]] * n
    k = 2.0 / (p + 1.0)
    for i in range(1, n):
        out[i] = arr[i] * k + out[i - 1] * (1.0 - k)
    return out


def std_rolling(arr: list[float], p: int) -> list[float]:
    n = len(arr)
    out = [0.0] * n
    for i in range(n):
        j = max(0, i - p + 1)
        win = arr[j : i + 1]
        m = sum(win) / len(win)
        var = sum((x - m) ** 2 for x in win) / len(win)
        out[i] = math.sqrt(max(var, 0.0))
    return out


def rsi(closes: list[float], p: int = 14) -> list[float]:
    n = len(closes)
    out = [50.0] * n
    if n < p + 2:
        return out
    g = sum(max(closes[i] - closes[i - 1], 0.0) for i in range(1, p + 1)) / p
    l = sum(max(closes[i - 1] - closes[i], 0.0) for i in range(1, p + 1)) / p
    out[p] = 100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l)
    for i in range(p + 1, n):
        d = closes[i] - closes[i - 1]
        g = (g * (p - 1) + max(d, 0.0)) / p
        l = (l * (p - 1) + max(-d, 0.0)) / p
        out[i] = 100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l)
    return out


def atr(bars: list[Bar], p: int = 14) -> list[float]:
    n = len(bars)
    if not n:
        return []
    tr = [bars[0].h - bars[0].l]
    for i in range(1, n):
        tr.append(max(bars[i].h - bars[i].l, abs(bars[i].h - bars[i - 1].c), abs(bars[i].l - bars[i - 1].c)))
    return ema(tr, p)


def williams_r(bars: list[Bar], p: int = 14) -> list[float]:
    n = len(bars)
    out = [-50.0] * n
    for i in range(p - 1, n):
        hh = max(b.h for b in bars[i - p + 1 : i + 1])
        ll = min(b.l for b in bars[i - p + 1 : i + 1])
        out[i] = -100.0 * (hh - bars[i].c) / (hh - ll) if hh > ll else -50.0
    return out


def adx(bars: list[Bar], p: int = 14) -> tuple[list[float], list[float], list[float]]:
    n = len(bars)
    adx_o = [20.0] * n
    pdi_o = [0.0] * n
    mdi_o = [0.0] * n
    if n < p * 2 + 2:
        return adx_o, pdi_o, mdi_o
    tr = [0.0] * n
    pdm = [0.0] * n
    mdm = [0.0] * n
    for i in range(1, n):
        up = bars[i].h - bars[i - 1].h
        dn = bars[i - 1].l - bars[i].l
        pdm[i] = up if (up > dn and up > 0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(bars[i].h - bars[i].l, abs(bars[i].h - bars[i - 1].c), abs(bars[i].l - bars[i - 1].c))
    atr_s = ema(tr, p)
    pdm_s = ema(pdm, p)
    mdm_s = ema(mdm, p)
    dx = [0.0] * n
    for i in range(p, n):
        if atr_s[i] <= 0:
            continue
        pdi = 100.0 * pdm_s[i] / atr_s[i]
        mdi = 100.0 * mdm_s[i] / atr_s[i]
        pdi_o[i] = pdi
        mdi_o[i] = mdi
        denom = pdi + mdi
        dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
    adx_o = ema(dx, p)
    return adx_o, pdi_o, mdi_o


def connors_rsi(closes: list[float]) -> list[float]:
    n = len(closes)
    r3 = rsi(closes, 3)
    streak = [0.0] * n
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            streak[i] = max(streak[i - 1], 0.0) + 1.0
        elif closes[i] < closes[i - 1]:
            streak[i] = min(streak[i - 1], 0.0) - 1.0
        else:
            streak[i] = 0.0
    r2_s = rsi(streak, 2)
    roc1 = [0.0] * n
    for i in range(1, n):
        roc1[i] = (closes[i] - closes[i - 1]) / closes[i - 1] if closes[i - 1] > 0 else 0.0
    pr = [50.0] * n
    win = 50
    for i in range(win, n):
        cur = roc1[i]
        sub = roc1[i - win : i]
        pr[i] = 100.0 * sum(1 for x in sub if x < cur) / win
    return [(r3[i] + r2_s[i] + pr[i]) / 3.0 for i in range(n)]


def build_sol_regime_map(sol_bars: list[Bar]) -> dict[int, str]:
    closes = [b.c for b in sol_bars]
    e200 = ema(closes, 200)
    reg: dict[int, str] = {}
    for i, b in enumerate(sol_bars):
        if i < 200:
            reg[b.ts] = "CHOP"
            continue
        r7d = (b.c - sol_bars[i - 168].c) / sol_bars[i - 168].c if i >= 168 and sol_bars[i - 168].c > 0 else 0.0
        if b.c > e200[i] and r7d > 0.03:
            reg[b.ts] = "BULL"
        elif b.c < e200[i] and r7d < -0.03:
            reg[b.ts] = "BEAR"
        else:
            reg[b.ts] = "CHOP"
    return reg


def build_indicators(bars: list[Bar]) -> dict[str, list[float]]:
    n = len(bars)
    closes = [b.c for b in bars]
    highs = [b.h for b in bars]
    lows = [b.l for b in bars]
    vols = [b.v for b in bars]
    mid20 = sma(closes, 20)
    sd20 = std_rolling(closes, 20)
    mid24 = sma(closes, 24)
    sd24 = std_rolling(closes, 24)
    e5 = ema(closes, 5)
    e35 = ema(closes, 35)
    ewo = [((e5[i] - e35[i]) / closes[i] * 100.0) if closes[i] > 0 else 0.0 for i in range(n)]
    adx14, pdi14, mdi14 = adx(bars, 14)
    atr14 = atr(bars, 14)
    e20 = ema(closes, 20)
    ha_close = [(bars[i].o + bars[i].h + bars[i].l + bars[i].c) / 4.0 for i in range(n)]
    ha_open = [bars[0].o] * n
    for i in range(1, n):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0
    ibs = [(bars[i].c - bars[i].l) / max(bars[i].h - bars[i].l, 1e-12) for i in range(n)]
    return {
        "ema12": ema(closes, 12),
        "ema20": e20,
        "ema26": ema(closes, 26),
        "ema50": ema(closes, 50),
        "ema200": ema(closes, 200),
        "sma5": sma(closes, 5),
        "sma14": sma(closes, 14),
        "sma18": sma(closes, 18),
        "bb_lo": [mid20[i] - 2.0 * sd20[i] for i in range(n)],
        "bb_mid": mid20,
        "bb_up": [mid20[i] + 2.0 * sd20[i] for i in range(n)],
        "bb_width_pct": [((4.0 * sd20[i]) / mid20[i] * 100.0) if mid20[i] > 0 else 0.0 for i in range(n)],
        "z24": [((closes[i] - mid24[i]) / sd24[i]) if sd24[i] > 0 else 0.0 for i in range(n)],
        "disp24": [(sd24[i] / mid24[i]) if mid24[i] > 0 else 0.0 for i in range(n)],
        "rsi14": rsi(closes, 14),
        "crsi": connors_rsi(closes),
        "willr14": williams_r(bars, 14),
        "ewo": ewo,
        "atr14": atr14,
        "adx14": adx14,
        "pdi14": pdi14,
        "mdi14": mdi14,
        "kc_up": [e20[i] + 2.0 * atr14[i] for i in range(n)],
        "vol_sma20": sma(vols, 20),
        "high24": [max(highs[max(0, i - 24) : i]) if i > 0 else highs[0] for i in range(n)],
        "donch_hi20": [max(highs[max(0, i - 20) : i]) if i > 0 else highs[0] for i in range(n)],
        "donch_lo10": [min(lows[max(0, i - 10) : i]) if i > 0 else lows[0] for i in range(n)],
        "ha_close": ha_close,
        "ha_open": ha_open,
        "ibs": ibs,
    }


def simulate_strategy(
    dataset: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    entry_fn: Callable,
    exit_fn: Callable,
    *,
    hard_sl_pct: float = 0.12,
    atr_sl_mult: float | None = None,
    atr_sl_bounds: tuple[float, float] = (0.07, 0.15),
    trail_activate: float | None = None,
    trail_dist: float = 0.02,
    chandelier_atr: float | None = None,
    max_hold: int = 36,
    cooldown: int = 6,
    start_idx: int = 210,
) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    for sym, bars in dataset.items():
        n = len(bars)
        if n <= start_idx + 20:
            continue
        split_ts = bars[n // 2].ts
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
            # Find closest SOL regime (rounded to hour or 4h)
            reg = sol_regime.get(b.ts) or sol_regime.get((b.ts // 3600) * 3600) or "CHOP"
            if in_pos:
                peak_px = max(peak_px, b.h)
                held = i - e_i
                # Update trailing / chandelier stop strictly using prior-bar peak at open, or live peak conservatively after checking SL first
                sl_hit = b.l <= stop_px
                if sl_hit:
                    xp = min(b.o, stop_px)
                    gross = (xp - e_px) * (NOTIONAL / e_px)
                    xf = leg_cost(NOTIONAL * (xp / e_px))
                    trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if bars[e_i].ts < split_ts else "OOS",
                        "regime": e_reg, "reason": "SL",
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
                    gross = (xp - e_px) * (NOTIONAL / e_px)
                    xf = leg_cost(NOTIONAL * (xp / e_px))
                    trades.append({
                        "sym": sym, "entry_ts": bars[e_i].ts, "exit_ts": b.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if bars[e_i].ts < split_ts else "OOS",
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
                e_fee = leg_cost(NOTIONAL)
                e_i = i + 1
                e_reg = reg
                in_pos = True
    return trades


def calc_stats(trades: list[dict[str, Any]], days: float = 200.0) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"n": 0, "wr": 0.0, "net": 0.0, "gross": 0.0, "fees": 0.0, "pf": 0.0, "exp": 0.0, "drag": 0.0, "dd": 0.0, "pct_day": 0.0}
    net = sum(t["net"] for t in trades)
    gross = sum(t["gross"] for t in trades)
    fees = sum(t["fees"] for t in trades)
    wins = [t["net"] for t in trades if t["net"] > 0]
    losses = [t["net"] for t in trades if t["net"] <= 0]
    gw = sum(wins)
    gl = abs(sum(losses))
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    gross_wins = sum(t["gross"] for t in trades if t["gross"] > 0)
    drag = (fees / gross_wins * 100.0) if gross_wins > 0 else 999.0
    # Equity curve DD on $100 bankroll
    eq = 100.0
    pk = 100.0
    max_dd = 0.0
    for t in sorted(trades, key=lambda x: x["exit_ts"]):
        eq += t["net"]
        pk = max(pk, eq)
        dd = (pk - eq) / pk * 100.0 if pk > 0 else 0.0
        max_dd = max(max_dd, dd)
    return {
        "n": n,
        "wr": len(wins) / n * 100.0,
        "net": net,
        "gross": gross,
        "fees": fees,
        "pf": pf,
        "exp": net / n,
        "drag": drag,
        "dd": max_dd,
        "pct_day": (net / 100.0) / max(days, 1.0) * 100.0,
    }


def ex_top_k(trades: list[dict[str, Any]], k: int = 2) -> list[dict[str, Any]]:
    by_sym: dict[str, float] = {}
    for t in trades:
        by_sym[t["sym"]] = by_sym.get(t["sym"], 0.0) + t["net"]
    top = {s for s, _ in sorted(by_sym.items(), key=lambda kv: kv[1], reverse=True)[:k]}
    return [t for t in trades if t["sym"] not in top]


def run_xs_momentum_4h(
    ds4h: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    top_k: int = 3,
    buf_k: int = 6,
    rebal_every: int = 12,  # every 48h
    lb_bars: int = 42,      # 7 days
) -> list[dict[str, Any]]:
    # Build aligned timestamp grid
    all_ts = sorted({b.ts for bs in ds4h.values() for b in bs})
    idx_map = {s: {b.ts: i for i, b in enumerate(bs)} for s, bs in ds4h.items()}
    inds = {s: build_indicators(bs) for s, bs in ds4h.items()}
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    split_ts = all_ts[len(all_ts) // 2]

    for step, ts in enumerate(all_ts):
        if step < 60 or step >= len(all_ts) - 1:
            continue
        reg = sol_regime.get(ts) or sol_regime.get((ts // 3600) * 3600) or "CHOP"
        # Check stops on open positions every 4h bar
        for sym in list(open_pos.keys()):
            i = idx_map[sym].get(ts)
            if i is None:
                continue
            b = ds4h[sym][i]
            pos = open_pos[sym]
            if b.l <= pos["stop_px"] or reg == "BEAR":
                xp = min(b.o, pos["stop_px"]) if b.l <= pos["stop_px"] else b.c
                gross = (xp - pos["e_px"]) * (NOTIONAL / pos["e_px"])
                xf = leg_cost(NOTIONAL * (xp / pos["e_px"]))
                trades.append({
                    "sym": sym, "entry_ts": pos["e_ts"], "exit_ts": ts,
                    "gross": gross, "fees": pos["e_fee"] + xf, "net": gross - pos["e_fee"] - xf,
                    "split": "IS" if pos["e_ts"] < split_ts else "OOS",
                    "regime": pos["reg"], "reason": "STOP" if b.l <= pos["stop_px"] else "REGIME",
                })
                del open_pos[sym]

        if step % rebal_every != 0 or reg == "BEAR":
            continue

        # Score universe by risk-adjusted 7d momentum (return / vol)
        scored: list[tuple[float, str]] = []
        breadth_up = 0
        breadth_tot = 0
        for sym, bs in ds4h.items():
            i = idx_map[sym].get(ts)
            if i is None or i < lb_bars + 2 or i >= len(bs) - 1:
                continue
            c = bs[i].c
            if c > inds[sym]["ema50"][i]:
                breadth_up += 1
            breadth_tot += 1
            ret = (c - bs[i - lb_bars].c) / bs[i - lb_bars].c if bs[i - lb_bars].c > 0 else 0.0
            rets = [(bs[j].c - bs[j - 1].c) / bs[j - 1].c for j in range(i - lb_bars + 1, i + 1) if bs[j - 1].c > 0]
            if not rets:
                continue
            m = sum(rets) / len(rets)
            vol = math.sqrt(sum((x - m) ** 2 for x in rets) / len(rets))
            if vol <= 0:
                continue
            score = ret / (vol * math.sqrt(len(rets)))
            scored.append((score, sym))

        if breadth_tot < 5 or (breadth_up / breadth_tot) < 0.40:
            continue
        scored.sort(reverse=True)
        ranks = {sym: r for r, (_, sym) in enumerate(scored)}
        score_map = {sym: sc for sc, sym in scored}

        # Exit holdings dropped past buffer or negative momentum
        for sym in list(open_pos.keys()):
            if ranks.get(sym, 999) >= buf_k or score_map.get(sym, -1.0) <= 0.0:
                i = idx_map[sym].get(ts)
                if i is None or i + 1 >= len(ds4h[sym]):
                    continue
                xp = ds4h[sym][i + 1].o
                pos = open_pos[sym]
                gross = (xp - pos["e_px"]) * (NOTIONAL / pos["e_px"])
                xf = leg_cost(NOTIONAL * (xp / pos["e_px"]))
                trades.append({
                    "sym": sym, "entry_ts": pos["e_ts"], "exit_ts": ts,
                    "gross": gross, "fees": pos["e_fee"] + xf, "net": gross - pos["e_fee"] - xf,
                    "split": "IS" if pos["e_ts"] < split_ts else "OOS",
                    "regime": pos["reg"], "reason": "ROTATE",
                })
                del open_pos[sym]

        # Enter top K with positive score above EMA20
        for sc, sym in scored[:top_k]:
            if sym in open_pos or sc <= 0.0 or len(open_pos) >= top_k:
                continue
            i = idx_map[sym].get(ts)
            if i is None or i + 1 >= len(ds4h[sym]):
                continue
            if ds4h[sym][i].c <= inds[sym]["ema20"][i]:
                continue
            e_px = ds4h[sym][i + 1].o
            if e_px <= 0:
                continue
            atr_d = max(0.10, min(0.18, 3.0 * inds[sym]["atr14"][i] / e_px))
            open_pos[sym] = {
                "e_px": e_px, "e_ts": ds4h[sym][i + 1].ts,
                "stop_px": e_px * (1.0 - atr_d), "e_fee": leg_cost(NOTIONAL), "reg": reg,
            }
    return trades


def main() -> None:
    ds1h = load_history()
    if "SOL" not in ds1h:
        print("SOL history missing — run dataset_builder first.")
        return
    ds4h = {s: resample_4h(bs) for s, bs in ds1h.items()}
    sol_reg = build_sol_regime_map(ds1h["SOL"])
    total_days = (ds1h["SOL"][-1].ts - ds1h["SOL"][0].ts) / 86400.0
    total_bars = sum(len(v) for v in ds1h.values())
    print(f"# Lab v7 — Multi-Regime Walk-Forward Tournament ({len(ds1h)} assets, {total_days:.1f}d, {total_bars:,} 1h bars)\n")

    reg_counts = {"BULL": 0, "CHOP": 0, "BEAR": 0}
    for v in sol_reg.values():
        reg_counts[v] = reg_counts.get(v, 0) + 1
    tot_r = max(sum(reg_counts.values()), 1)
    print(
        f"SOL Regime Breakdown: BULL {reg_counts['BULL']/tot_r*100:.1f}% | "
        f"CHOP {reg_counts['CHOP']/tot_r*100:.1f}% | BEAR {reg_counts['BEAR']/tot_r*100:.1f}%\n"
    )

    strategies_1h: list[tuple[str, Callable, Callable, dict[str, Any]]] = [
        # Current MemeArena Live Baselines
        (
            "BASE_rsi_swing_1h",
            lambda bs, ind, i, r: ind["rsi14"][i - 1] < 40 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.0,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 60.0,
            {"hard_sl_pct": 0.12, "max_hold": 36},
        ),
        (
            "BASE_bb_reclaim_1h",
            lambda bs, ind, i, r: bs[i - 1].c < ind["bb_lo"][i - 1] and bs[i].c > ind["bb_lo"][i] and bs[i].c > bs[i].o and ind["bb_width_pct"][i] >= 4.0,
            lambda bs, ind, i, h, u: bs[i].c >= ind["bb_up"][i],
            {"hard_sl_pct": 0.12, "max_hold": 36},
        ),
        (
            "BASE_pb_reclaim_1h",
            lambda bs, ind, i, r: ind["high24"][i] > 0 and -0.22 <= (bs[i].c - ind["high24"][i]) / ind["high24"][i] <= -0.08 and bs[i].c > bs[i].o and bs[i].c > bs[i - 1].c and bs[i].v >= 0.75 * ind["vol_sma20"][i],
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 60.0,
            {"hard_sl_pct": 0.12, "max_hold": 24},
        ),
        # 1. NFI-Style Multi-Filter Dip Reclaim
        (
            "NFI_dip_reclaim_1h",
            lambda bs, ind, i, r: r != "BEAR" and bs[i].c < ind["ema26"][i] * 0.965 and bs[i].c < ind["bb_lo"][i] and ind["rsi14"][i] < 36 and ind["willr14"][i] < -80 and (ind["ewo"][i] > -10 or ind["ewo"][i] > ind["ewo"][i - 1]) and bs[i].c > bs[i].o,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0 or (bs[i].c >= ind["bb_mid"][i] and u > 0.025),
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.07, 0.14), "trail_activate": 0.04, "trail_dist": 0.03, "max_hold": 48},
        ),
        # 2. BB_RPB_TSL (Deadfish + Williams%R + Trail Offset)
        (
            "BB_RPB_TSL_1h",
            lambda bs, ind, i, r: r != "BEAR" and bs[i].c < ind["ema12"][i] * 0.972 and bs[i].c < ind["bb_lo"][i] and ind["willr14"][i] < -75 and bs[i].v >= 0.75 * ind["vol_sma20"][i],
            lambda bs, ind, i, h, u: bs[i].c >= ind["ema20"][i] * 1.012 or ind["rsi14"][i] >= 65.0,
            {"hard_sl_pct": 0.10, "trail_activate": 0.035, "trail_dist": 0.015, "max_hold": 48},
        ),
        # 3. SMAOffsetProtect + EWO (Dual Mode)
        (
            "SMAOffset_EWO_1h",
            lambda bs, ind, i, r: bs[i].c < ind["sma14"][i] * 0.965 and bs[i].v >= 0.8 * ind["vol_sma20"][i] and ((ind["ewo"][i] > 2.0 and ind["rsi14"][i] < 50) or (r != "BEAR" and ind["ewo"][i] < -8.0 and ind["rsi14"][i] < 30)),
            lambda bs, ind, i, h, u: bs[i].c > ind["sma18"][i] * 1.025,
            {"hard_sl_pct": 0.10, "trail_activate": 0.04, "trail_dist": 0.018, "max_hold": 36},
        ),
        # 4. CombinedBinHAndCluc High-Displacement Capitulation
        (
            "BinHAndCluc_1h",
            lambda bs, ind, i, r: r != "BEAR" and abs(ind["bb_mid"][i] - ind["bb_lo"][i]) > bs[i].c * 0.020 and (
                (abs(bs[i].c - bs[i - 1].c) > bs[i].c * 0.030 and abs(bs[i].c - bs[i].l) < abs(ind["bb_mid"][i] - ind["bb_lo"][i]) * 0.25 and bs[i].c < ind["bb_lo"][i - 1] and bs[i].c <= bs[i - 1].c)
                or (ind["ha_close"][i] < ind["ema50"][i] * 0.96 and ind["ha_close"][i] < ind["bb_lo"][i] and bs[i].v > 1.2 * ind["vol_sma20"][i] and ind["ha_close"][i] > ind["ha_open"][i])
            ),
            lambda bs, ind, i, h, u: bs[i].c >= ind["bb_mid"][i] or (ind["adx14"][i] > 25 and bs[i].c >= ind["bb_up"][i]),
            {"hard_sl_pct": 0.10, "max_hold": 36},
        ),
        # 5. Regime-Filtered Z-Score Mean Reversion (dispersion >= 2.5%)
        (
            "ZScore_MR_1h",
            lambda bs, ind, i, r: r != "BEAR" and ind["adx14"][i] < 30 and ind["disp24"][i] >= 0.025 and ind["z24"][i] <= -2.0 and bs[i].c > bs[i].o,
            lambda bs, ind, i, h, u: ind["z24"][i] >= 0.0 or ind["z24"][i] <= -3.5,
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.08, 0.12), "max_hold": 36},
        ),
    ]

    strategies_4h: list[tuple[str, Callable, Callable, dict[str, Any]]] = [
        # 6. Connors RSI + IBS on 4h (macro uptrend)
        (
            "CRSI_IBS_4h",
            lambda bs, ind, i, r: bs[i].c > ind["ema200"][i] and (ind["atr14"][i] / max(bs[i].c, 1e-12)) >= 0.025 and ind["crsi"][i] <= 15.0 and ind["ibs"][i] <= 0.25,
            lambda bs, ind, i, h, u: bs[i].c > ind["sma5"][i] or (ind["ibs"][i] >= 0.80 and u > 0.015),
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.08, 0.14), "max_hold": 12, "cooldown": 2, "start_idx": 205},
        ),
        # 7. Donchian/KC Breakout Trend Following on 4h (Chandelier trail)
        (
            "Donch_KC_Break_4h",
            lambda bs, ind, i, r: ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i] and ind["adx14"][i] > 22 and ind["pdi14"][i] > ind["mdi14"][i] and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i],
            lambda bs, ind, i, h, u: bs[i].c < ind["donch_lo10"][i],
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.08, 0.15), "chandelier_atr": 3.0, "max_hold": 60, "cooldown": 3, "start_idx": 205},
        ),
        # 8. 4h RSI Oversold Swing (lower turnover version of rsi_swing)
        (
            "RSI_Swing_4h",
            lambda bs, ind, i, r: r != "BEAR" and ind["rsi14"][i - 1] < 38 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.5,
            lambda bs, ind, i, h, u: ind["rsi14"][i] >= 62.0,
            {"hard_sl_pct": 0.12, "max_hold": 24, "cooldown": 3, "start_idx": 205},
        ),
        # 9. 4h Z-Score MR inside EMA200 uptrend
        (
            "ZScore_MR_4h",
            lambda bs, ind, i, r: bs[i].c > ind["ema200"][i] and ind["disp24"][i] >= 0.03 and ind["z24"][i] <= -1.8 and bs[i].c > bs[i].o,
            lambda bs, ind, i, h, u: ind["z24"][i] >= 0.3,
            {"atr_sl_mult": 2.5, "atr_sl_bounds": (0.08, 0.14), "max_hold": 24, "cooldown": 3, "start_idx": 205},
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, e_fn, x_fn, kw in strategies_1h:
        tr = simulate_strategy(ds1h, sol_reg, e_fn, x_fn, **kw)
        results.append({"name": name, "trades": tr})
    for name, e_fn, x_fn, kw in strategies_4h:
        tr = simulate_strategy(ds4h, sol_reg, e_fn, x_fn, **kw)
        results.append({"name": name, "trades": tr})

    # 10. Cross-Sectional Risk-Adjusted Momentum Rotation (4h)
    tr_xs = run_xs_momentum_4h(ds4h, sol_reg, top_k=3, buf_k=6, rebal_every=12, lb_bars=42)
    results.append({"name": "XS_Mom_VolTgt_4h", "trades": tr_xs})

    print("| Strategy | N | WR% | Net $ | PF | Exp $ | Drag% | DD% | IS $ | OOS $ | ExTop2 $ | ExTop2 PF | %/day |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ranked = []
    for r in results:
        tr = r["trades"]
        st = calc_stats(tr, total_days)
        st_is = calc_stats([t for t in tr if t["split"] == "IS"], total_days / 2)
        st_oos = calc_stats([t for t in tr if t["split"] == "OOS"], total_days / 2)
        st_ex = calc_stats(ex_top_k(tr, 2), total_days)
        ranked.append((st_ex["net"], st["pf"], r["name"], st, st_is, st_oos, st_ex, tr))

    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    summary_rows = []
    for _, _, name, st, st_is, st_oos, st_ex, tr in ranked:
        print(
            f"| `{name}` | {st['n']:4d} | {st['wr']:4.1f}% | ${st['net']:+6.2f} | {st['pf']:4.2f} | "
            f"${st['exp']:+.3f} | {st['drag']:5.1f}% | {st['dd']:5.1f}% | ${st_is['net']:+6.2f} | "
            f"${st_oos['net']:+6.2f} | ${st_ex['net']:+6.2f} | {st_ex['pf']:4.2f} | {st['pct_day']:+.3f}% |"
        )
        # Regime breakdown
        by_reg = {rg: calc_stats([t for t in tr if t["regime"] == rg], total_days) for rg in ("BULL", "CHOP", "BEAR")}
        summary_rows.append({
            "name": name, "full": st, "is": st_is, "oos": st_oos, "ex_top2": st_ex, "regimes": by_reg,
        })

    print("\n## Regime Breakdown (Net $ / PF / N)")
    print("| Strategy | BULL | CHOP | BEAR |")
    print("|---|---|---|---|")
    for row in summary_rows:
        rg = row["regimes"]
        print(
            f"| `{row['name']}` | "
            f"${rg['BULL']['net']:+.2f} (PF {rg['BULL']['pf']:.2f}, n={rg['BULL']['n']}) | "
            f"${rg['CHOP']['net']:+.2f} (PF {rg['CHOP']['pf']:.2f}, n={rg['CHOP']['n']}) | "
            f"${rg['BEAR']['net']:+.2f} (PF {rg['BEAR']['pf']:.2f}, n={rg['BEAR']['n']}) |"
        )

    out_json = Path("data/lab_v7_results.json")
    out_json.write_text(json.dumps({"days": total_days, "assets": len(ds1h), "rows": summary_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to {out_json}")


if __name__ == "__main__":
    main()
