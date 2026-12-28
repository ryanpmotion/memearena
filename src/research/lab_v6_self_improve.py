"""Lab v6 — Self-Improvement Quant Sprint (ADX, MFI, OBV, VWAP, ATR-SL).

Empirically tests newly researched quantitative crypto techniques against the
current Arena champions (pb_08_22_x60, rsi_40_x60, bb_reclaim) on the exact
14 real Solana pools (~10.5d, 1h candles, realistic DEX costs, SL-first fills).

Anti-overfitting: every candidate MUST report:
  - Full 14 pools (All)
  - Outlier-stripped 13 pools (No-SOLC)
  - Chronological In-Sample (IS) vs Out-of-Sample (OOS)
  - Fee drag % (pass bar < 25%)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from src.research.backtest_lab import Candle, atr_series, ema_series, rsi_series, sma_series
from src.research.lab_v2 import _cost, load_cached_dataset, metrics, resample
from src.research.lab_v3 import bb_series


def adx_series(cs: list[Candle], period: int = 14) -> list[float]:
    n = len(cs)
    out = [20.0] * n
    if n < period * 2 + 2:
        return out
    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up = cs[i].h - cs[i - 1].h
        dn = cs[i - 1].l - cs[i].l
        plus_dm[i] = up if (up > dn and up > 0) else 0.0
        minus_dm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(cs[i].h - cs[i].l, abs(cs[i].h - cs[i - 1].c), abs(cs[i].l - cs[i - 1].c))

    def _wilder(arr: list[float]) -> list[float]:
        res = [0.0] * n
        s = sum(arr[1 : period + 1])
        res[period] = s
        for i in range(period + 1, n):
            s = s - (s / period) + arr[i]
            res[i] = s
        return res

    atr_s = _wilder(tr)
    pdm_s = _wilder(plus_dm)
    mdm_s = _wilder(minus_dm)
    dx = [0.0] * n
    for i in range(period, n):
        if atr_s[i] <= 0:
            continue
        pdi = 100.0 * pdm_s[i] / atr_s[i]
        mdi = 100.0 * mdm_s[i] / atr_s[i]
        denom = pdi + mdi
        dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
    if n > period * 2:
        adx = sum(dx[period : period * 2]) / period
        out[period * 2 - 1] = adx
        for i in range(period * 2, n):
            adx = (adx * (period - 1) + dx[i]) / period
            out[i] = adx
    return out


def mfi_series(cs: list[Candle], period: int = 14) -> list[float]:
    n = len(cs)
    out = [50.0] * n
    if n < period + 2:
        return out
    tp = [(c.h + c.l + c.c) / 3.0 for c in cs]
    rmf = [tp[i] * cs[i].v for i in range(n)]
    pos = [0.0] * n
    neg = [0.0] * n
    for i in range(1, n):
        if tp[i] > tp[i - 1]:
            pos[i] = rmf[i]
        elif tp[i] < tp[i - 1]:
            neg[i] = rmf[i]
    for i in range(period, n):
        pf = sum(pos[i - period + 1 : i + 1])
        nf = sum(neg[i - period + 1 : i + 1])
        if nf <= 0:
            out[i] = 100.0 if pf > 0 else 50.0
        else:
            out[i] = 100.0 - (100.0 / (1.0 + pf / nf))
    return out


def obv_series(cs: list[Candle]) -> list[float]:
    n = len(cs)
    out = [0.0] * n
    for i in range(1, n):
        if cs[i].c > cs[i - 1].c:
            out[i] = out[i - 1] + cs[i].v
        elif cs[i].c < cs[i - 1].c:
            out[i] = out[i - 1] - cs[i].v
        else:
            out[i] = out[i - 1]
    return out


def rolling_vwap_series(cs: list[Candle], window: int = 24) -> list[float]:
    n = len(cs)
    out = [c.c for c in cs]
    for i in range(n):
        j = max(0, i - window + 1)
        pv = sum(((cs[k].h + cs[k].l + cs[k].c) / 3.0) * cs[k].v for k in range(j, i + 1))
        vv = sum(cs[k].v for k in range(j, i + 1))
        if vv > 0:
            out[i] = pv / vv
    return out


def build_ind(cs: list[Candle]) -> dict:
    n = len(cs)
    closes = [c.c for c in cs]
    highs = [c.h for c in cs]
    vols = [c.v for c in cs]
    lo, mid, up = bb_series(closes, 20, 2.0)
    return {
        "ema20": ema_series(closes, 20),
        "rsi14": rsi_series(closes, 14),
        "atr14": atr_series(cs, 14),
        "adx14": adx_series(cs, 14),
        "mfi14": mfi_series(cs, 14),
        "obv": obv_series(cs),
        "vwap24": rolling_vwap_series(cs, 24),
        "vol_sma20": sma_series(vols, 20),
        "bb_lo": lo,
        "bb_mid": mid,
        "bb_up": up,
        "high24": [max(highs[max(0, j - 24) : j]) if j > 0 else highs[0] for j in range(n)],
    }


def run_sim(
    ds: dict[str, list[Candle]],
    entry_fn: Callable,
    exit_fn: Callable,
    hard_sl_pct: float = 0.12,
    atr_sl_mult: float | None = None,
    max_hold: int = 36,
    cooldown: int = 6,
    notional: float = 8.0,
) -> list[dict]:
    trades: list[dict] = []
    for sym, cs in ds.items():
        n = len(cs)
        if n < 60:
            continue
        split_i = n // 2
        ind = build_ind(cs)
        in_pos = False
        e_i = 0
        e_px = 0.0
        stop_px = 0.0
        e_fee = 0.0
        cool_until = 0
        for i in range(30, n - 1):
            if in_pos:
                c = cs[i]
                held = i - e_i
                if c.l <= stop_px:
                    xp = min(c.o, stop_px)
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _cost(notional * (xp / e_px), True)
                    trades.append({
                        "sym": sym, "entry_ts": cs[e_i].ts, "exit_ts": c.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                        "split": "IS" if e_i < split_i else "OOS",
                    })
                    in_pos = False
                    cool_until = i + cooldown
                elif exit_fn(cs, ind, i, held, e_px) or held >= max_hold:
                    xp = cs[i + 1].o if i + 1 < n else c.c
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _cost(notional * (xp / e_px), True)
                    trades.append({
                        "sym": sym, "entry_ts": cs[e_i].ts, "exit_ts": c.ts,
                        "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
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
                if atr_sl_mult is not None and ind["atr14"][i] > 0:
                    sl_dist = max(0.06, min(0.18, (atr_sl_mult * ind["atr14"][i]) / e_px))
                else:
                    sl_dist = hard_sl_pct
                stop_px = e_px * (1.0 - sl_dist)
                e_fee = _cost(notional, True)
                e_i = i + 1
                in_pos = True
    return trades


def _row(name: str, t_all: list[dict], t_ns: list[dict]) -> str:
    ma = metrics(t_all)
    mn = metrics(t_ns)
    mo_a = metrics([t for t in t_all if t["split"] == "OOS"])
    mo_n = metrics([t for t in t_ns if t["split"] == "OOS"])
    return (
        f"| `{name}` | {ma['n']:2d} | {ma['wr']:5.1f}% | ${ma['net']:+5.2f} | {ma['pf']:5.2f} | {ma['drag']:4.1f}% | ${mo_a['net']:+5.2f} || "
        f"{mn['n']:2d} | ${mn['net']:+5.2f} | {mn['pf']:5.2f} | ${mo_n['net']:+5.2f} |"
    )


def main() -> None:
    ds15 = load_cached_dataset()
    ds1h = {s: resample(cs, 4) for s, cs in ds15.items()}
    ds1h_ns = {s: cs for s, cs in ds1h.items() if s != "SOLC"}

    rsi_x60 = lambda cs, ind, i, held, epx: ind["rsi14"][i] >= 60.0
    mfi_x60 = lambda cs, ind, i, held, epx: ind["mfi14"][i] >= 60.0
    bb_xup = lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_up"][i]

    def pb_base(cs, ind, i):
        hi = ind["high24"][i]
        if hi <= 0:
            return False
        pb = (cs[i].c - hi) / hi
        return -0.22 <= pb <= -0.08 and cs[i].c > cs[i].o and cs[i].c > cs[i - 1].c and cs[i].v >= 0.75 * ind["vol_sma20"][i]

    def rsi_base(cs, ind, i):
        return ind["rsi14"][i - 1] < 40.0 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.0

    def bb_base(cs, ind, i):
        return cs[i - 1].c < ind["bb_lo"][i - 1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o

    tests = [
        # Baselines (current live champions)
        ("BASE pb_08_22_x60", pb_base, rsi_x60, 0.12, None, 36),
        ("BASE rsi_40_x60", rsi_base, rsi_x60, 0.12, None, 36),
        ("BASE bb_reclaim", bb_base, bb_xup, 0.12, None, 36),
        # 1. ADX Regime Filter (only trade ranges, avoid strong trend knives)
        ("pb + ADX<25", lambda cs, ind, i: pb_base(cs, ind, i) and ind["adx14"][i] < 25.0, rsi_x60, 0.12, None, 36),
        ("pb + ADX<30", lambda cs, ind, i: pb_base(cs, ind, i) and ind["adx14"][i] < 30.0, rsi_x60, 0.12, None, 36),
        ("rsi40 + ADX<25", lambda cs, ind, i: rsi_base(cs, ind, i) and ind["adx14"][i] < 25.0, rsi_x60, 0.12, None, 36),
        ("rsi40 + ADX<30", lambda cs, ind, i: rsi_base(cs, ind, i) and ind["adx14"][i] < 30.0, rsi_x60, 0.12, None, 36),
        ("bb + ADX<25", lambda cs, ind, i: bb_base(cs, ind, i) and ind["adx14"][i] < 25.0, bb_xup, 0.12, None, 36),
        # 2. MFI (Volume-weighted RSI) strategies & filters
        ("NEW mfi35_to_60", lambda cs, ind, i: ind["mfi14"][i - 1] < 35.0 and ind["mfi14"][i] >= ind["mfi14"][i - 1] + 2.0, mfi_x60, 0.12, None, 36),
        ("NEW mfi40_to_65", lambda cs, ind, i: ind["mfi14"][i - 1] < 40.0 and ind["mfi14"][i] >= ind["mfi14"][i - 1] + 2.0, lambda cs, ind, i, h, e: ind["mfi14"][i] >= 65.0, 0.12, None, 36),
        ("rsi40 + MFI<45", lambda cs, ind, i: rsi_base(cs, ind, i) and ind["mfi14"][i] < 45.0, rsi_x60, 0.12, None, 36),
        ("pb + MFI<55", lambda cs, ind, i: pb_base(cs, ind, i) and ind["mfi14"][i] < 55.0, rsi_x60, 0.12, None, 36),
        # 3. OBV Accumulation Filter (confirm buying volume backs reclaim)
        ("pb + OBV_rising", lambda cs, ind, i: pb_base(cs, ind, i) and ind["obv"][i] > ind["obv"][i - 1], rsi_x60, 0.12, None, 36),
        ("rsi40 + OBV_rising", lambda cs, ind, i: rsi_base(cs, ind, i) and ind["obv"][i] > ind["obv"][i - 1], rsi_x60, 0.12, None, 36),
        # 4. Rolling 24h VWAP Anchor
        ("NEW vwap_dip_rsi60", lambda cs, ind, i: cs[i].c < ind["vwap24"][i] * 0.94 and cs[i].c > cs[i].o and cs[i].c > cs[i - 1].c and cs[i].v >= 0.8 * ind["vol_sma20"][i], rsi_x60, 0.12, None, 36),
        ("NEW vwap_reclaim_rsi60", lambda cs, ind, i: cs[i - 1].c < ind["vwap24"][i - 1] and cs[i].c > ind["vwap24"][i] and cs[i].v >= 1.0 * ind["vol_sma20"][i], rsi_x60, 0.12, None, 36),
        # 5. Dynamic ATR Stop Loss (Freqtrade pattern, clamped 6-18%)
        ("pb + ATR_SL_2.0", pb_base, rsi_x60, 0.12, 2.0, 36),
        ("pb + ATR_SL_2.5", pb_base, rsi_x60, 0.12, 2.5, 36),
        ("rsi40 + ATR_SL_2.0", rsi_base, rsi_x60, 0.12, 2.0, 36),
        ("rsi40 + ATR_SL_2.5", rsi_base, rsi_x60, 0.12, 2.5, 36),
        # 6. Combined Winner Hypotheses
        ("pb + ADX<30 + VWAP", lambda cs, ind, i: pb_base(cs, ind, i) and ind["adx14"][i] < 30.0 and cs[i].c < ind["vwap24"][i], rsi_x60, 0.12, None, 36),
        ("rsi40 + below_VWAP", lambda cs, ind, i: rsi_base(cs, ind, i) and cs[i].c < ind["vwap24"][i], rsi_x60, 0.12, None, 36),
    ]

    print("# Lab v6 — Self-Improvement Sprint (ADX / MFI / OBV / VWAP / ATR-SL)")
    print("| Strategy | All N | WR% | Net $ | PF | Drag% | OOS $ || NS N | NS Net $ | NS PF | NS OOS $ |")
    print("|---|---:|---:|---:|---:|---:|---:||---:|---:|---:|---:|")
    for name, e_fn, x_fn, sl, atr_m, mh in tests:
        ta = run_sim(ds1h, e_fn, x_fn, hard_sl_pct=sl, atr_sl_mult=atr_m, max_hold=mh)
        tn = run_sim(ds1h_ns, e_fn, x_fn, hard_sl_pct=sl, atr_sl_mult=atr_m, max_hold=mh)
        print(_row(name, ta, tn))


if __name__ == "__main__":
    main()
