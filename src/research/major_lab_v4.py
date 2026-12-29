"""MajorArena Lab v4 — 730-Day (2-Year) 4h Backtest, CHOP/BEAR Alpha & Fee Stress.

Tests on ~730 days of real Binance Vision 4h klines across the 16-major universe:
  1. Re-tests live BULL champions & baselines at 0.10% RT Maker ($12 notional):
     - `donch_kc_4h_bull`
     - `donch_turtle_4h_bull`
     - `donch_turtle_4h_nb`
     - `ema_pullback_4h`
     - `short_ema_pb_4h_bear` (existing live BEAR baseline for comparison)
  2. Tests CHOP & BEAR candidate strategies (zero lookahead: signal[t] -> fill open[t+1], SL-first):
     - `bear_short_donch_4h`
     - `bear_short_ema_pullback_4h`
     - `chop_squeeze_breakout_4h`
     - `btc_eth_sol_rsi2_chop_4h`
     - `paxg_safe_haven_bear_4h`
     - `bull_turtle_plus_bear_short` (if any BEAR passes ExTop2 PF > 1.15 and OOS > 0)
  3. Compares 0.10% RT Maker vs 0.20% RT Taker fee sensitivity for top winners.
  4. Saves `data/major_lab_v4_results.json` and `data/major_lab_v4_report.md` with PROMOTE / WATCH / REJECT verdicts.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from src.research.major_lab import (
    DATA_DIR,
    HEADERS,
    MAJOR_PAIRS,
    NOTIONAL_USD,
    Bar,
    build_btc_regime_map,
    build_major_indicators,
)

REPORT_JSON = Path("data/major_lab_v4_results.json")
REPORT_MD = Path("data/major_lab_v4_report.md")

# 730 days * 6 4h-bars/day = 4,380 bars + 210 warmup bars = 4,590 bars (~765d total, ~730d evaluated)
TARGET_4H_BARS = 4590
BAR_SEC_4H = 14400


def fetch_binance_4h(pair: str, total_bars: int = TARGET_4H_BARS) -> list[Bar]:
    """Fetch up to `total_bars` completed 4h klines from Binance Vision via paginated limit=1000 calls."""
    url = "https://data-api.binance.vision/api/v3/klines"
    rows: list[list[Any]] = []
    end_ms: int | None = None
    now_s = int(time.time())
    with httpx.Client(timeout=15.0, headers=HEADERS) as client:
        while len(rows) < total_bars:
            params: dict[str, Any] = {"symbol": pair, "interval": "4h", "limit": 1000}
            if end_ms is not None:
                params["endTime"] = end_ms
            r = client.get(url, params=params)
            r.raise_for_status()
            batch = r.json()
            if not batch or not isinstance(batch, list):
                break
            rows = batch + rows
            first_ts = int(batch[0][0])
            if end_ms is not None and first_ts >= end_ms:
                break
            end_ms = first_ts - 1
            if len(batch) < 1000:
                break
            time.sleep(0.12)
    seen: dict[int, Bar] = {}
    for k in rows:
        ts = int(k[0] // 1000)
        if now_s - ts < BAR_SEC_4H:  # drop incomplete forming 4h bar
            continue
        seen[ts] = Bar(ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7]))
    return [seen[t] for t in sorted(seen)][-total_bars:]


def ensure_dataset_4h(refresh: bool = False, total_bars: int = TARGET_4H_BARS) -> dict[str, list[Bar]]:
    """Load or fetch ~730d 4h klines cached in `data/major_ohlcv_history/{SYM}_4h.json`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[Bar]] = {}
    for sym, pair in MAJOR_PAIRS:
        path = DATA_DIR / f"{sym}_4h.json"
        if not refresh and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            bars = [Bar(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in raw["bars"]]
            if len(bars) >= 1000:
                out[sym] = bars
                continue
        print(f"Fetching 4h klines for {sym} ({pair})...")
        bars = fetch_binance_4h(pair, total_bars=total_bars)
        path.write_text(
            json.dumps({"symbol": sym, "pair": pair, "interval": "4h", "bars": [[b.ts, b.o, b.h, b.l, b.c, b.v] for b in bars]}),
            encoding="utf-8",
        )
        out[sym] = bars
        time.sleep(0.15)
    return out


def build_v4_indicators(bars: list[Bar]) -> dict[str, list[Any]]:
    """Extend `build_major_indicators` with causal 4h Donchian-20 low, Donchian-10 high, and BB width p25."""
    ind = build_major_indicators(bars)
    n = len(bars)
    highs = [b.h for b in bars]
    lows = [b.l for b in bars]
    ind["donch_lo20"] = [min(lows[max(0, i - 20) : i]) if i > 0 else lows[0] for i in range(n)]
    ind["donch_hi10"] = [max(highs[max(0, i - 10) : i]) if i > 0 else highs[0] for i in range(n)]

    bb_w = [
        (ind["bb_up"][i] - ind["bb_lo"][i]) / max(ind["sma20"][i], 1e-12)
        for i in range(n)
    ]
    bb_w_p25 = [0.0] * n
    for i in range(n):
        win = sorted(bb_w[max(0, i - 119) : i + 1])
        idx = int(0.25 * (len(win) - 1))
        bb_w_p25[i] = win[idx]
    ind["bb_width"] = bb_w
    ind["bb_width_p25"] = bb_w_p25
    return ind


def summarize_trades(
    name: str,
    direction: str,
    trades: list[dict[str, Any]],
    *,
    mid_ts: int,
    eval_days: float,
    rt_cost_pct: float,
) -> dict[str, Any]:
    def _stats(ts: list[dict[str, Any]]) -> tuple[float, float, float, float]:
        if not ts:
            return 0.0, 0.0, 0.0, 0.0
        wins = [t["net"] for t in ts if t["net"] > 0]
        losses = [abs(t["net"]) for t in ts if t["net"] <= 0]
        pf = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)
        wr = len(wins) / len(ts) * 100.0
        return sum(t["net"] for t in ts), pf, wr, sum(t["fee"] for t in ts)

    net_all, pf_all, wr_all, fee_all = _stats(trades)
    is_t = [t for t in trades if t["entry_ts"] < mid_ts]
    oos_t = [t for t in trades if t["entry_ts"] >= mid_ts]
    is_net, is_pf, _, _ = _stats(is_t)
    oos_net, oos_pf, _, _ = _stats(oos_t)

    sorted_by_net = sorted(trades, key=lambda t: t["net"], reverse=True)
    ex2 = sorted_by_net[2:] if len(sorted_by_net) > 2 else []
    ex2_net, ex2_pf, _, _ = _stats(ex2)

    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    for t in sorted(trades, key=lambda x: x["exit_ts"]):
        eq += t["net"]
        peak = max(peak, eq)
        dd = (peak - eq) / peak * 100.0
        max_dd = max(max_dd, dd)

    gross_wins = sum(t["gross"] for t in trades if t["gross"] > 0)
    fee_drag = (fee_all / gross_wins * 100.0) if gross_wins > 0 else (999.0 if fee_all > 0 else 0.0)

    return {
        "name": name,
        "timeframe": "4h",
        "direction": direction,
        "rt_cost_bps": round(rt_cost_pct * 10000, 1),
        "n": len(trades),
        "trades_per_day": round(len(trades) / eval_days, 2),
        "wr_pct": round(wr_all, 1),
        "net_usd": round(net_all, 2),
        "pf": round(pf_all, 2),
        "ex2_net": round(ex2_net, 2),
        "ex2_pf": round(ex2_pf, 2),
        "is_net": round(is_net, 2),
        "is_pf": round(is_pf, 2),
        "oos_net": round(oos_net, 2),
        "oos_pf": round(oos_pf, 2),
        "max_dd_pct": round(max_dd, 1),
        "fee_drag_pct": round(fee_drag, 1),
        "days": round(eval_days, 1),
    }


def simulate_v4(
    name: str,
    dataset: dict[str, list[Bar]],
    ind_cache: dict[str, dict[str, list[Any]]],
    regime_map: dict[int, str],
    signal_fn: Callable[[list[Bar], dict[str, list[Any]], int, str, str | None], tuple[str | None, bool, float | None]],
    *,
    direction_label: str = "LONG",
    sl_pct: float = 0.08,
    atr_trail_mult: float | None = None,
    max_hold_bars: int = 48,
    rt_cost_pct: float = 0.0010,
    only_symbols: set[str] | None = None,
    mid_ts: int,
    eval_days: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Zero-lookahead 4h simulator (`signal[i] -> fill open[i+1]`, SL-first intra-bar).

    `signal_fn(bars, ind, i, reg, cur_dir)` returns `(enter_dir, exit_flag, custom_stop_px)`:
      - `enter_dir`: `"LONG"`, `"SHORT"`, or `None`
      - `exit_flag`: `True` to exit an open position at `open[i+1]`
      - `custom_stop_px`: optional explicit stop price computed strictly from bar `i` or earlier
    """
    trades: list[dict[str, Any]] = []

    for sym, bars in dataset.items():
        if only_symbols is not None and sym not in only_symbols:
            continue
        if len(bars) < 220:
            continue
        ind = ind_cache[sym]
        in_pos = False
        pos_dir = "LONG"
        entry_px = 0.0
        entry_i = 0
        entry_ts = 0
        entry_reg = "CHOP"
        stop_px = 0.0
        peak_h = 0.0
        trough_l = 0.0

        for i in range(210, len(bars) - 1):
            reg = regime_map.get(bars[i].ts, "CHOP")
            enter_dir, exit_flag, custom_stop = signal_fn(bars, ind, i, reg, pos_dir if in_pos else None)
            nxt = bars[i + 1]

            if not in_pos:
                if enter_dir in ("LONG", "SHORT"):
                    in_pos = True
                    pos_dir = enter_dir
                    entry_px = nxt.o
                    entry_i = i + 1
                    entry_ts = nxt.ts
                    entry_reg = reg
                    peak_h = nxt.h
                    trough_l = nxt.l
                    if pos_dir == "LONG":
                        base_sl = entry_px * (1.0 - sl_pct)
                        stop_px = max(base_sl, custom_stop) if custom_stop is not None else base_sl
                        if atr_trail_mult is not None:
                            stop_px = max(stop_px, entry_px - atr_trail_mult * ind["atr14"][i])
                    else:
                        base_sl = entry_px * (1.0 + sl_pct)
                        stop_px = min(base_sl, custom_stop) if custom_stop is not None else base_sl
                        if atr_trail_mult is not None:
                            stop_px = min(stop_px, entry_px + atr_trail_mult * ind["atr14"][i])
            else:
                exit_px = 0.0
                if pos_dir == "LONG":
                    if atr_trail_mult is not None:
                        stop_px = max(stop_px, peak_h - atr_trail_mult * ind["atr14"][i])
                    if nxt.l <= stop_px:
                        exit_px = min(stop_px, nxt.o)
                    elif exit_flag or (i + 1 - entry_i) >= max_hold_bars:
                        exit_px = nxt.o
                    peak_h = max(peak_h, nxt.h)
                else:
                    if atr_trail_mult is not None:
                        stop_px = min(stop_px, trough_l + atr_trail_mult * ind["atr14"][i])
                    if nxt.h >= stop_px:
                        exit_px = max(stop_px, nxt.o)
                    elif exit_flag or (i + 1 - entry_i) >= max_hold_bars:
                        exit_px = nxt.o
                    trough_l = min(trough_l, nxt.l)

                if exit_px > 0:
                    raw_ret = (exit_px - entry_px) / entry_px if pos_dir == "LONG" else (entry_px - exit_px) / entry_px
                    gross = NOTIONAL_USD * raw_ret
                    fee = NOTIONAL_USD * rt_cost_pct
                    trades.append({
                        "strategy": name,
                        "sym": sym,
                        "dir": pos_dir,
                        "entry_ts": entry_ts,
                        "exit_ts": nxt.ts,
                        "reg": entry_reg,
                        "gross": gross,
                        "fee": fee,
                        "net": gross - fee,
                    })
                    in_pos = False

    summary = summarize_trades(
        name, direction_label, trades, mid_ts=mid_ts, eval_days=eval_days, rt_cost_pct=rt_cost_pct
    )
    return summary, trades


def assign_verdict(row: dict[str, Any], taker_row: dict[str, Any] | None = None) -> str:
    """Apply strict anti-overfitting promotion gates."""
    gates_ok = (
        row["n"] >= 30
        and row["pf"] >= 1.25
        and row["ex2_pf"] > 1.15
        and row["is_net"] > 0.0
        and row["oos_net"] > 0.0
        and row["max_dd_pct"] <= 16.0
    )
    if gates_ok:
        if taker_row is not None and taker_row["pf"] < 1.10:
            return "WATCH"
        return "PROMOTE"
    if row["net_usd"] > 0.0 and row["pf"] >= 1.10 and row["ex2_pf"] >= 1.00:
        return "WATCH"
    return "REJECT"


def build_strategies() -> list[dict[str, Any]]:
    """Define live BULL champions/baselines + CHOP & BEAR candidates."""
    return [
        # --- Live BULL Champions & Baselines ---
        {
            "name": "donch_kc_4h_bull",
            "group": "LIVE_BULL",
            "dir": "LONG",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 48,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (
                    r == "BULL" and ind["ema20"][i] > ind["ema50"][i] and bs[i].c > ind["ema200"][i]
                    and ind["adx14"][i] > 22.0 and ind["pdi14"][i] > ind["mdi14"][i]
                    and bs[i].c > ind["donch_hi20"][i] and bs[i].c > ind["kc_up"][i]
                ) else None,
                r == "BEAR" or bs[i].c < ind["donch_lo10"][i],
                None,
            ),
        },
        {
            "name": "donch_turtle_4h_bull",
            "group": "LIVE_BULL",
            "dir": "LONG",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 48,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (r == "BULL" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 20.0) else None,
                bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
                None,
            ),
        },
        {
            "name": "donch_turtle_4h_nb",
            "group": "BASELINE",
            "dir": "LONG",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 48,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (r != "BEAR" and bs[i].c > ind["donch_hi20"][i] and ind["adx14"][i] > 20.0) else None,
                bs[i].c < ind["donch_lo10"][i] or r == "BEAR",
                None,
            ),
        },
        {
            "name": "ema_pullback_4h",
            "group": "BASELINE",
            "dir": "LONG",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 36,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (
                    r != "BEAR" and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
                    and bs[i].l <= ind["ema21"][i] and bs[i].c > ind["ema21"][i] and bs[i].c > bs[i].o
                ) else None,
                bs[i].c < ind["ema55"][i],
                None,
            ),
        },
        {
            "name": "short_ema_pb_4h_bear",
            "group": "LIVE_BEAR_REF",
            "dir": "SHORT",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 36,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "SHORT" if (
                    r == "BEAR" and ind["ema21"][i] < ind["ema55"][i] < ind["ema200"][i]
                    and bs[i].h >= ind["ema21"][i] and bs[i].c < ind["ema21"][i] and bs[i].c < bs[i].o
                ) else None,
                bs[i].c > ind["ema55"][i] or r == "BULL",
                None,
            ),
        },
        # --- CHOP & BEAR Candidates ---
        {
            "name": "bear_short_donch_4h",
            "group": "CANDIDATE_BEAR",
            "dir": "SHORT",
            "sl_pct": 0.08,
            "atr_trail_mult": 2.5,
            "max_hold": 48,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "SHORT" if (
                    r == "BEAR" and ind["ema50"][i] < ind["ema200"][i]
                    and bs[i].c < ind["donch_lo20"][i]
                ) else None,
                bs[i].c > ind["donch_hi10"][i] or r == "BULL",
                None,
            ),
        },
        {
            "name": "bear_short_ema_pullback_4h",
            "group": "CANDIDATE_BEAR",
            "dir": "SHORT",
            "sl_pct": 0.08,
            "atr_trail_mult": None,
            "max_hold": 36,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                "SHORT" if (
                    r == "BEAR" and ind["ema20"][i] < ind["ema50"][i]
                    and bs[i].h >= ind["ema20"][i] and bs[i].c < ind["ema20"][i] and bs[i].c < bs[i].o
                ) else None,
                bs[i].c > ind["ema50"][i] or r == "BULL",
                bs[i].h * 1.003,
            ),
        },
        {
            "name": "chop_squeeze_breakout_4h",
            "group": "CANDIDATE_CHOP",
            "dir": "LONG/SHORT",
            "sl_pct": 0.06,
            "atr_trail_mult": None,
            "max_hold": 36,
            "only_symbols": None,
            "fn": lambda bs, ind, i, r, cur_dir: (
                (
                    "LONG" if (bs[i].c > ind["bb_up"][i]) else (
                        "SHORT" if (bs[i].c < ind["bb_lo"][i]) else None
                    )
                ) if (
                    r == "CHOP"
                    and ind["bb_width"][i - 1] <= ind["bb_width_p25"][i - 1]
                    and bs[i].v > 1.5 * max(ind["vol_sma20"][i], 1e-12)
                ) else None,
                (
                    (bs[i].c < ind["sma20"][i] or r == "BEAR")
                    if cur_dir == "LONG"
                    else ((bs[i].c > ind["sma20"][i] or r == "BULL") if cur_dir == "SHORT" else False)
                ),
                None,
            ),
        },
        {
            "name": "btc_eth_sol_rsi2_chop_4h",
            "group": "CANDIDATE_CHOP",
            "dir": "LONG",
            "sl_pct": 0.04,
            "atr_trail_mult": None,
            "max_hold": 24,
            "only_symbols": {"BTC", "ETH", "SOL", "BNB"},
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (r == "CHOP" and ind["rsi2"][i] < 10.0) else None,
                ind["rsi2"][i] > 60.0 or r == "BEAR",
                None,
            ),
        },
        {
            "name": "paxg_safe_haven_bear_4h",
            "group": "CANDIDATE_BEAR",
            "dir": "LONG",
            "sl_pct": 0.04,
            "atr_trail_mult": None,
            "max_hold": 180,
            "only_symbols": {"PAXG"},
            "fn": lambda bs, ind, i, r, cur_dir: (
                "LONG" if (r == "BEAR" and bs[i].c > ind["ema50"][i]) else None,
                r != "BEAR" or bs[i].c < ind["ema50"][i],
                None,
            ),
        },
    ]


def main(refresh: bool = False) -> None:
    dataset = ensure_dataset_4h(refresh=refresh, total_bars=TARGET_4H_BARS)
    ind_cache = {sym: build_v4_indicators(bars) for sym, bars in dataset.items()}

    btc_bars = dataset["BTC"]
    regime_map = build_btc_regime_map(btc_bars)

    eval_start_ts = btc_bars[210].ts
    max_ts = max(b[-1].ts for b in dataset.values())
    min_ts = min(b[0].ts for b in dataset.values())
    mid_ts = (eval_start_ts + max_ts) // 2
    eval_days = max((max_ts - eval_start_ts) / 86400.0, 1.0)
    span_days = max((max_ts - min_ts) / 86400.0, 1.0)

    # Regime distribution over evaluated window
    reg_counts = {"BULL": 0, "CHOP": 0, "BEAR": 0}
    for b in btc_bars[210:]:
        reg = regime_map.get(b.ts, "CHOP")
        reg_counts[reg] = reg_counts.get(reg, 0) + 1
    tot_reg = sum(reg_counts.values()) or 1

    asset_coverage = {
        sym: {
            "bars": len(bs),
            "days": round((bs[-1].ts - bs[0].ts) / 86400.0, 1),
            "start": datetime.fromtimestamp(bs[0].ts, tz=timezone.utc).strftime("%Y-%m-%d"),
            "end": datetime.fromtimestamp(bs[-1].ts, tz=timezone.utc).strftime("%Y-%m-%d"),
        }
        for sym, bs in dataset.items()
    }

    specs = build_strategies()
    maker_rows: list[dict[str, Any]] = []
    trades_by_name: dict[str, list[dict[str, Any]]] = {}
    spec_by_name: dict[str, dict[str, Any]] = {s["name"]: s for s in specs}

    for s in specs:
        row, trs = simulate_v4(
            s["name"],
            dataset,
            ind_cache,
            regime_map,
            s["fn"],
            direction_label=s["dir"],
            sl_pct=s["sl_pct"],
            atr_trail_mult=s["atr_trail_mult"],
            max_hold_bars=s["max_hold"],
            rt_cost_pct=0.0010,
            only_symbols=s["only_symbols"],
            mid_ts=mid_ts,
            eval_days=eval_days,
        )
        row["group"] = s["group"]
        maker_rows.append(row)
        trades_by_name[s["name"]] = trs

    # Check if any BEAR candidate (or live BEAR baseline) passes ExTop2 PF > 1.15 and OOS > 0
    bull_candidates = [r for r in maker_rows if r["group"] == "LIVE_BULL"]
    best_bull = max(bull_candidates, key=lambda r: (r["net_usd"], r["ex2_pf"]))

    bear_candidates = [r for r in maker_rows if r["group"] in ("CANDIDATE_BEAR", "LIVE_BEAR_REF")]
    passing_bears = [r for r in bear_candidates if r["ex2_pf"] > 1.15 and r["oos_net"] > 0.0]

    combined_info: dict[str, Any] = {"gate_passed": False, "components": None, "summary": None}
    if passing_bears:
        best_bear = max(passing_bears, key=lambda r: (r["ex2_pf"], r["net_usd"]))
        # Also specifically build `bull_turtle_plus_bear_short` with donch_turtle_4h_bull + best_bear
        bull_for_combo = next((r for r in maker_rows if r["name"] == "donch_turtle_4h_bull"), best_bull)
        combo_trades = trades_by_name[bull_for_combo["name"]] + trades_by_name[best_bear["name"]]
        combo_row = summarize_trades(
            "bull_turtle_plus_bear_short",
            "LONG+SHORT",
            combo_trades,
            mid_ts=mid_ts,
            eval_days=eval_days,
            rt_cost_pct=0.0010,
        )
        combo_row["group"] = "PORTFOLIO_COMBO"
        maker_rows.append(combo_row)
        trades_by_name["bull_turtle_plus_bear_short"] = combo_trades
        combined_info = {
            "gate_passed": True,
            "components": [bull_for_combo["name"], best_bear["name"]],
            "summary": combo_row,
        }

    # Fee sensitivity (0.10% RT Maker vs 0.20% RT Taker) for top winners & all standalone strategies
    taker_by_name: dict[str, dict[str, Any]] = {}
    for s in specs:
        t_row, _ = simulate_v4(
            s["name"],
            dataset,
            ind_cache,
            regime_map,
            s["fn"],
            direction_label=s["dir"],
            sl_pct=s["sl_pct"],
            atr_trail_mult=s["atr_trail_mult"],
            max_hold_bars=s["max_hold"],
            rt_cost_pct=0.0020,
            only_symbols=s["only_symbols"],
            mid_ts=mid_ts,
            eval_days=eval_days,
        )
        taker_by_name[s["name"]] = t_row

    if combined_info["gate_passed"]:
        b_name, br_name = combined_info["components"]
        _, b_tr_20 = simulate_v4(
            b_name, dataset, ind_cache, regime_map, spec_by_name[b_name]["fn"],
            direction_label=spec_by_name[b_name]["dir"], sl_pct=spec_by_name[b_name]["sl_pct"],
            atr_trail_mult=spec_by_name[b_name]["atr_trail_mult"], max_hold_bars=spec_by_name[b_name]["max_hold"],
            rt_cost_pct=0.0020, only_symbols=spec_by_name[b_name]["only_symbols"],
            mid_ts=mid_ts, eval_days=eval_days,
        )
        _, br_tr_20 = simulate_v4(
            br_name, dataset, ind_cache, regime_map, spec_by_name[br_name]["fn"],
            direction_label=spec_by_name[br_name]["dir"], sl_pct=spec_by_name[br_name]["sl_pct"],
            atr_trail_mult=spec_by_name[br_name]["atr_trail_mult"], max_hold_bars=spec_by_name[br_name]["max_hold"],
            rt_cost_pct=0.0020, only_symbols=spec_by_name[br_name]["only_symbols"],
            mid_ts=mid_ts, eval_days=eval_days,
        )
        taker_by_name["bull_turtle_plus_bear_short"] = summarize_trades(
            "bull_turtle_plus_bear_short",
            "LONG+SHORT",
            b_tr_20 + br_tr_20,
            mid_ts=mid_ts,
            eval_days=eval_days,
            rt_cost_pct=0.0020,
        )

    for row in maker_rows:
        t_row = taker_by_name.get(row["name"])
        row["verdict"] = assign_verdict(row, t_row)

    maker_rows.sort(key=lambda r: (r["ex2_pf"], r["pf"], r["net_usd"]), reverse=True)

    # Top 2 standalone winners by ExTop2 PF (with N >= 20) for explicit fee sensitivity highlight
    standalone_ranked = sorted(
        [r for r in maker_rows if r["group"] != "PORTFOLIO_COMBO" and r["n"] >= 20],
        key=lambda r: (r["ex2_pf"], r["pf"], r["net_usd"]),
        reverse=True,
    )
    top2_names = [r["name"] for r in standalone_ranked[:2]]
    fee_sensitivity = []
    for nm in top2_names:
        m = next(r for r in maker_rows if r["name"] == nm)
        tk = taker_by_name[nm]
        fee_sensitivity.append({
            "name": nm,
            "maker_10bps": {
                "n": m["n"], "wr_pct": m["wr_pct"], "net_usd": m["net_usd"],
                "pf": m["pf"], "ex2_pf": m["ex2_pf"], "is_net": m["is_net"], "oos_net": m["oos_net"],
                "max_dd_pct": m["max_dd_pct"], "fee_drag_pct": m["fee_drag_pct"],
            },
            "taker_20bps": {
                "n": tk["n"], "wr_pct": tk["wr_pct"], "net_usd": tk["net_usd"],
                "pf": tk["pf"], "ex2_pf": tk["ex2_pf"], "is_net": tk["is_net"], "oos_net": tk["oos_net"],
                "max_dd_pct": tk["max_dd_pct"], "fee_drag_pct": tk["fee_drag_pct"],
            },
        })

    payload = {
        "meta": {
            "assets": len(dataset),
            "span_days": round(span_days, 1),
            "eval_days": round(eval_days, 1),
            "notional_usd": NOTIONAL_USD,
            "rt_maker_bps": 10.0,
            "rt_taker_bps": 20.0,
            "btc_regime_pct": {k: round(v / tot_reg * 100.0, 1) for k, v in reg_counts.items()},
            "is_window": f"{datetime.fromtimestamp(eval_start_ts, tz=timezone.utc).strftime('%Y-%m-%d')} -> {datetime.fromtimestamp(mid_ts, tz=timezone.utc).strftime('%Y-%m-%d')}",
            "oos_window": f"{datetime.fromtimestamp(mid_ts, tz=timezone.utc).strftime('%Y-%m-%d')} -> {datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime('%Y-%m-%d')}",
            "asset_coverage": asset_coverage,
        },
        "strategies_maker_10bps": maker_rows,
        "strategies_taker_20bps": list(taker_by_name.values()),
        "top2_fee_sensitivity": fee_sensitivity,
        "combined_portfolio": combined_info,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build Markdown report
    btc_cov = asset_coverage["BTC"]
    lines = [
        "# MajorArena Lab v4 — 730-Day (2-Year) 4h Backtest Report",
        f"- **Universe**: {len(dataset)} majors | **Data Span**: {btc_cov['start']} to {btc_cov['end']} ({btc_cov['bars']} 4h bars, ~{span_days:.1f}d total / {eval_days:.1f}d evaluated post-EMA200 warmup)",
        f"- **Execution Model**: Zero lookahead (`signal[t]` close -> fill `open[t+1]`), SL-first intra-bar (gap-clamped), `${NOTIONAL_USD:.0f}` notional/trade",
        f"- **BTC 4h Macro Regime**: BULL `{reg_counts['BULL']/tot_reg*100:.1f}%` | CHOP `{reg_counts['CHOP']/tot_reg*100:.1f}%` | BEAR `{reg_counts['BEAR']/tot_reg*100:.1f}%`",
        f"- **IS / OOS Split**: IS `{payload['meta']['is_window']}` | OOS `{payload['meta']['oos_window']}`",
        "",
        "## 1. Strategy Tournament (0.10% RT Maker Fee)",
        "| Strategy | Group | Dir | N | Tr/d | WR% | Net $ | PF | ExTop2 PF | IS Net | OOS Net | MaxDD% | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in maker_rows:
        lines.append(
            f"| `{r['name']}` | {r['group']} | {r['direction']} | {r['n']} | {r['trades_per_day']:.2f} | "
            f"{r['wr_pct']:.1f}% | `${r['net_usd']:+.2f}` | {r['pf']:.2f} | {r['ex2_pf']:.2f} | "
            f"`${r['is_net']:+.2f}` | `${r['oos_net']:+.2f}` | {r['max_dd_pct']:.1f}% | **{r['verdict']}** |"
        )

    lines.extend([
        "",
        "## 2. Combined BULL + BEAR Portfolio Gate",
    ])
    if combined_info["gate_passed"]:
        cs = combined_info["summary"]
        lines.append(
            f"- **Gate PASSED** (`ExTop2 PF > 1.15` & `OOS Net > 0`): Combined `{combined_info['components'][0]}` + `{combined_info['components'][1]}` -> "
            f"N={cs['n']}, WR={cs['wr_pct']:.1f}%, Net=`${cs['net_usd']:+.2f}`, PF={cs['pf']:.2f}, ExTop2 PF={cs['ex2_pf']:.2f}, "
            f"IS=`${cs['is_net']:+.2f}`, OOS=`${cs['oos_net']:+.2f}`, MaxDD={cs['max_dd_pct']:.1f}%."
        )
    else:
        lines.append(
            "- **Gate NOT MET**: No BEAR strategy achieved both `ExTop2 PF > 1.15` and `OOS Net > 0` over the 730-day window; `bull_turtle_plus_bear_short` omitted."
        )

    lines.extend([
        "",
        "## 3. Fee Sensitivity — Top 2 Standalone Winners (0.10% RT Maker vs 0.20% RT Taker)",
        "| Strategy | Fee Tier | N | WR% | Net $ | PF | ExTop2 PF | IS Net | OOS Net | MaxDD% | Drag% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for item in fee_sensitivity:
        nm = item["name"]
        for label, d in [("0.10% Maker", item["maker_10bps"]), ("0.20% Taker", item["taker_20bps"])]:
            lines.append(
                f"| `{nm}` | {label} | {d['n']} | {d['wr_pct']:.1f}% | `${d['net_usd']:+.2f}` | {d['pf']:.2f} | "
                f"{d['ex2_pf']:.2f} | `${d['is_net']:+.2f}` | `${d['oos_net']:+.2f}` | {d['max_dd_pct']:.1f}% | {d['fee_drag_pct']:.1f}% |"
            )

    lines.extend([
        "",
        "## 4. Promotion Gate Criteria",
        "- **PROMOTE**: `N >= 30`, `PF >= 1.25`, `ExTop2 PF > 1.15`, `IS Net > 0`, `OOS Net > 0`, `MaxDD <= 16.0%`, and `Taker 0.20% PF >= 1.10`.",
        "- **WATCH**: `Net $ > 0`, `PF >= 1.10`, `ExTop2 PF >= 1.00`, missing one stability/sample/fee gate.",
        "- **REJECT**: Fails profitability, PF, or ExTop2 PF floors.",
    ])

    md = "\n".join(lines) + "\n"
    REPORT_MD.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
