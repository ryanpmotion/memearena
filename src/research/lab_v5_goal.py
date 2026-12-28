"""Lab v5 — Portfolio Simulation & Capital Path to $20/day ($600/month).

Replays the 14 cached real Solana Raydium/Orca/Meteora pools (~10.5 days, 1h resampled)
with realistic DEX costs (0.25% swap + 0.20% slip + $0.01 gas per leg), SL-first fills,
and exact portfolio constraints (max_strategies_per_mint=1, max_open_positions, exposure cap).

Reports BOTH All-14 pools AND No-SOLC (13 pools, outlier-stripped) so we never fool
ourselves with a single +556% outlier.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from src.research.backtest_lab import Candle, ema_series, rsi_series, sma_series
from src.research.lab_v2 import _cost, load_cached_dataset, metrics, resample
from src.research.lab_v3 import bb_series


@dataclass(frozen=True)
class StrategySpec:
    name: str
    entry_fn: Callable[[list[Candle], dict, int], bool]
    exit_fn: Callable[[list[Candle], dict, int, int, float], bool]
    hard_sl_pct: float = 0.12
    max_hold: int = 24
    cooldown: int = 6


def _build_indicators(cs: list[Candle]) -> dict:
    n = len(cs)
    closes = [c.c for c in cs]
    highs = [c.h for c in cs]
    vols = [c.v for c in cs]
    lo, mid, up = bb_series(closes, 20, 2.0)
    return {
        "ema9": ema_series(closes, 9),
        "ema20": ema_series(closes, 20),
        "ema50": ema_series(closes, 50),
        "rsi14": rsi_series(closes, 14),
        "vol_sma20": sma_series(vols, 20),
        "bb_lo": lo,
        "bb_mid": mid,
        "bb_up": up,
        "high24": [max(highs[max(0, j - 24) : j]) if j > 0 else highs[0] for j in range(n)],
    }


def simulate_solo(ds: dict[str, list[Candle]], spec: StrategySpec, notional: float = 8.0) -> tuple[list[dict], float]:
    """Run one strategy standalone across all pools with $8 fixed notional."""
    trades: list[dict] = []
    min_ts = math.inf
    max_ts = 0.0
    for sym, cs in ds.items():
        n = len(cs)
        if n < 60:
            continue
        min_ts = min(min_ts, cs[30].ts)
        max_ts = max(max_ts, cs[-1].ts)
        split_i = n // 2
        ind = _build_indicators(cs)
        in_pos = False
        e_i = 0
        e_px = 0.0
        e_fee = 0.0
        cool_until = 0
        for i in range(30, n - 1):
            if in_pos:
                c = cs[i]
                held = i - e_i
                stop_px = e_px * (1.0 - spec.hard_sl_pct)
                if c.l <= stop_px:
                    xp = min(c.o, stop_px)
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _cost(notional * (xp / e_px), True)
                    trades.append({"sym": sym, "strat": spec.name, "entry_ts": cs[e_i].ts, "exit_ts": c.ts,
                                   "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                                   "split": "IS" if e_i < split_i else "OOS"})
                    in_pos = False
                    cool_until = i + spec.cooldown
                elif spec.exit_fn(cs, ind, i, held, e_px) or held >= spec.max_hold:
                    xp = cs[i + 1].o if i + 1 < n else c.c
                    gross = (xp - e_px) * (notional / e_px)
                    xf = _cost(notional * (xp / e_px), True)
                    trades.append({"sym": sym, "strat": spec.name, "entry_ts": cs[e_i].ts, "exit_ts": c.ts,
                                   "gross": gross, "fees": e_fee + xf, "net": gross - e_fee - xf,
                                   "split": "IS" if e_i < split_i else "OOS"})
                    in_pos = False
                    cool_until = i + spec.cooldown
                continue
            if i < cool_until:
                continue
            if spec.entry_fn(cs, ind, i):
                nxt = cs[i + 1]
                if nxt.o <= 0:
                    continue
                e_px = nxt.o
                e_fee = _cost(notional, True)
                e_i = i + 1
                in_pos = True
    days = max(1.0, (max_ts - min_ts) / 86400.0) if max_ts > min_ts else 10.5
    return trades, days


def simulate_portfolio(
    ds: dict[str, list[Candle]],
    specs: list[StrategySpec],
    bankroll: float = 100.0,
    pos_pct: float = 0.08,
    max_exposure_pct: float = 0.40,
    max_open: int = 5,
    max_per_mint: int = 1,
) -> dict:
    """Chronological multi-strategy portfolio replay with exact equity & duplicate-mint cap."""
    ind_by_sym = {s: _build_indicators(cs) for s, cs in ds.items() if len(cs) >= 60}
    cs_by_sym = {s: cs for s, cs in ds.items() if len(cs) >= 60}
    ts_set = sorted({c.ts for cs in cs_by_sym.values() for c in cs[30:-1]})
    if not ts_set:
        return {"trades": [], "days": 10.5, "equity": bankroll, "net": 0.0, "max_dd_pct": 0.0}

    idx_map = {s: {c.ts: i for i, c in enumerate(cs)} for s, cs in cs_by_sym.items()}
    days = max(1.0, (ts_set[-1] - ts_set[0]) / 86400.0)

    cash = bankroll
    peak_eq = bankroll
    max_dd_pct = 0.0
    # open_pos[(spec.name, sym)] = dict
    open_pos: dict[tuple[str, str], dict] = {}
    cool_until_ts: dict[tuple[str, str], float] = {}
    trades: list[dict] = []

    for ts in ts_set:
        # 1. Process exits first (SL-first)
        closed_keys = []
        for (sname, sym), pos in open_pos.items():
            i = idx_map[sym].get(ts)
            if i is None:
                continue
            cs = cs_by_sym[sym]
            ind = ind_by_sym[sym]
            c = cs[i]
            spec = pos["spec"]
            held = i - pos["e_i"]
            stop_px = pos["e_px"] * (1.0 - spec.hard_sl_pct)
            xp = None
            if c.l <= stop_px:
                xp = min(c.o, stop_px)
            elif spec.exit_fn(cs, ind, i, held, pos["e_px"]) or held >= spec.max_hold:
                xp = cs[i + 1].o if i + 1 < len(cs) else c.c
            if xp is not None:
                proceeds = pos["qty"] * xp
                xf = _cost(proceeds, True)
                gross = proceeds - pos["notional"]
                net = gross - pos["e_fee"] - xf
                cash += max(0.0, proceeds - xf)
                trades.append({
                    "sym": sym, "strat": sname, "entry_ts": pos["e_ts"], "exit_ts": ts,
                    "gross": gross, "fees": pos["e_fee"] + xf, "net": net,
                    "split": "OOS" if i >= len(cs) // 2 else "IS",
                })
                cool_until_ts[(sname, sym)] = ts + spec.cooldown * 3600.0
                closed_keys.append((sname, sym))
        for k in closed_keys:
            del open_pos[k]

        # Mark-to-market equity
        open_val = 0.0
        for (_sname, sym), pos in open_pos.items():
            i = idx_map[sym].get(ts)
            px = cs_by_sym[sym][i].c if i is not None else pos["last_px"]
            pos["last_px"] = px
            open_val += pos["qty"] * px
        eq = cash + open_val
        peak_eq = max(peak_eq, eq)
        dd = ((peak_eq - eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd)

        # 2. Evaluate entries
        for spec in specs:
            for sym, cs in cs_by_sym.items():
                if len(open_pos) >= max_open:
                    break
                key = (spec.name, sym)
                if key in open_pos or ts < cool_until_ts.get(key, 0.0):
                    continue
                if sum(1 for (_s, m) in open_pos if m == sym) >= max_per_mint:
                    continue
                i = idx_map[sym].get(ts)
                if i is None or i < 30 or i >= len(cs) - 1:
                    continue
                ind = ind_by_sym[sym]
                if not spec.entry_fn(cs, ind, i):
                    continue
                open_val = sum(p["qty"] * p["last_px"] for p in open_pos.values())
                eq_now = cash + open_val
                rem_exp = max(0.0, eq_now * max_exposure_pct - open_val)
                size = min(eq_now * pos_pct, rem_exp, max(0.0, cash - 0.50))
                if size < 2.0:
                    continue
                nxt = cs[i + 1]
                if nxt.o <= 0:
                    continue
                ef = _cost(size, True)
                qty = (size - ef) / nxt.o
                cash -= size
                open_pos[key] = {
                    "spec": spec, "e_i": i + 1, "e_ts": nxt.ts, "e_px": nxt.o,
                    "last_px": nxt.o, "notional": size, "e_fee": ef, "qty": qty,
                }

    # Close remaining open positions at final candle close (mark-to-market)
    for (sname, sym), pos in list(open_pos.items()):
        xp = cs_by_sym[sym][-1].c
        proceeds = pos["qty"] * xp
        xf = _cost(proceeds, True)
        cash += max(0.0, proceeds - xf)
        gross = proceeds - pos["notional"]
        trades.append({
            "sym": sym, "strat": sname, "entry_ts": pos["e_ts"], "exit_ts": cs_by_sym[sym][-1].ts,
            "gross": gross, "fees": pos["e_fee"] + xf, "net": gross - pos["e_fee"] - xf,
            "split": "OOS",
        })
    return {
        "trades": trades,
        "days": days,
        "equity": cash,
        "net": cash - bankroll,
        "net_pct": (cash - bankroll) / bankroll * 100.0,
        "max_dd_pct": max_dd_pct,
    }


def main() -> None:
    ds15 = load_cached_dataset()
    ds1h = {s: resample(cs, 4) for s, cs in ds15.items()}
    ds1h_ns = {s: cs for s, cs in ds1h.items() if s != "SOLC"}

    rsi_exit55 = lambda cs, ind, i, held, epx: ind["rsi14"][i] >= 55.0
    rsi_exit60 = lambda cs, ind, i, held, epx: ind["rsi14"][i] >= 60.0
    bb_exit_up = lambda cs, ind, i, held, epx: cs[i].c >= ind["bb_up"][i]

    def pb_fn(min_pb: float, max_pb: float, min_vol: float):
        def _e(cs, ind, i):
            hi = ind["high24"][i]
            if hi <= 0:
                return False
            pb = (cs[i].c - hi) / hi
            return (
                -max_pb <= pb <= -min_pb
                and cs[i].c > cs[i].o
                and cs[i].c > cs[i - 1].c
                and cs[i].v >= min_vol * ind["vol_sma20"][i]
            )
        return _e

    specs = {
        "rsi_35_1.5": StrategySpec(
            "rsi_35_1.5",
            lambda cs, ind, i: ind["rsi14"][i - 1] < 35.0 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.5,
            rsi_exit55, max_hold=24,
        ),
        "rsi_40_1.0": StrategySpec(
            "rsi_40_1.0",
            lambda cs, ind, i: ind["rsi14"][i - 1] < 40.0 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.0,
            rsi_exit55, max_hold=24,
        ),
        "rsi_40_1.0_x60": StrategySpec(
            "rsi_40_1.0_x60",
            lambda cs, ind, i: ind["rsi14"][i - 1] < 40.0 and ind["rsi14"][i] >= ind["rsi14"][i - 1] + 1.0,
            rsi_exit60, max_hold=36,
        ),
        "bb_reclaim": StrategySpec(
            "bb_reclaim",
            lambda cs, ind, i: cs[i - 1].c < ind["bb_lo"][i - 1] and cs[i].c > ind["bb_lo"][i] and cs[i].c > cs[i].o,
            bb_exit_up, max_hold=24,
        ),
        "pb_10_20_v09": StrategySpec("pb_10_20_v09", pb_fn(0.10, 0.20, 0.90), rsi_exit55, max_hold=24),
        "pb_08_22_v075": StrategySpec("pb_08_22_v075", pb_fn(0.08, 0.22, 0.75), rsi_exit55, max_hold=24),
        "pb_10_20_x60": StrategySpec("pb_10_20_x60", pb_fn(0.10, 0.20, 0.90), rsi_exit60, max_hold=36),
        "pb_12_25_v08": StrategySpec("pb_12_25_v08", pb_fn(0.12, 0.25, 0.80), rsi_exit55, max_hold=36),
    }

    print("# Lab v5 — Path to $20/day ($600/month)")
    print()
    print("## Part 1: Solo Strategy Comparison ($8 fixed notional, 24–36h cap)")
    print("| Strategy | All N | WR% | Net $ | PF | Drag% | OOS $ || No-SOLC N | Net $ | PF | OOS $ |")
    print("|---|---:|---:|---:|---:|---:|---:||---:|---:|---:|---:|")
    for name, sp in specs.items():
        t_all, _ = simulate_solo(ds1h, sp, 8.0)
        t_ns, _ = simulate_solo(ds1h_ns, sp, 8.0)
        ma = metrics(t_all)
        mn = metrics(t_ns)
        mo_a = metrics([t for t in t_all if t["split"] == "OOS"])
        mo_n = metrics([t for t in t_ns if t["split"] == "OOS"])
        print(
            f"| `{name}` | {ma['n']} | {ma['wr']:.1f}% | ${ma['net']:+.2f} | {ma['pf']:.2f} | {ma['drag']:.1f}% | ${mo_a['net']:+.2f} || "
            f"{mn['n']} | ${mn['net']:+.2f} | {mn['pf']:.2f} | ${mo_n['net']:+.2f} |"
        )

    print()
    print("## Part 2: Portfolio Replay & Exact Capital Needed for $20/day ($600/month)")
    print("| Portfolio (pos% / exp%) | All N | Net% | %/day | PF | DD% | Cap for $20/d || No-SOLC Net% | %/day | PF | DD% | Cap for $20/d |")
    print("|---|---:|---:|---:|---:|---:|---:||---:|---:|---:|---:|---:|")

    portfolios = [
        ("Live_v7 (rsi40+bb+pb) 8%/40%", [specs["rsi_40_1.0"], specs["bb_reclaim"], specs["pb_10_20_v09"]], 0.08, 0.40, 5),
        ("Conserv (rsi35+bb+pb) 8%/40%", [specs["rsi_35_1.5"], specs["bb_reclaim"], specs["pb_10_20_v09"]], 0.08, 0.40, 5),
        ("WideExit (rsi40x60+bb+pbx60) 8%/40%", [specs["rsi_40_1.0_x60"], specs["bb_reclaim"], specs["pb_10_20_x60"]], 0.08, 0.40, 5),
        ("HighVel (rsi40+bb+pb08_22) 8%/40%", [specs["rsi_40_1.0"], specs["bb_reclaim"], specs["pb_08_22_v075"]], 0.08, 0.40, 5),
        ("Live_v7_Scale 12%/60%", [specs["rsi_40_1.0"], specs["bb_reclaim"], specs["pb_10_20_v09"]], 0.12, 0.60, 5),
        ("WideExit_Scale 12%/60%", [specs["rsi_40_1.0_x60"], specs["bb_reclaim"], specs["pb_10_20_x60"]], 0.12, 0.60, 5),
    ]

    for label, sp_list, pp, ep, mo in portfolios:
        ra = simulate_portfolio(ds1h, sp_list, 100.0, pp, ep, mo, 1)
        rn = simulate_portfolio(ds1h_ns, sp_list, 100.0, pp, ep, mo, 1)
        ma = metrics(ra["trades"])
        mn = metrics(rn["trades"])
        d_a = ra["net_pct"] / ra["days"]
        d_n = rn["net_pct"] / rn["days"]
        cap_a = f"${20.0 / (d_a / 100.0):,.0f}" if d_a > 0 else "N/A"
        cap_n = f"${20.0 / (d_n / 100.0):,.0f}" if d_n > 0 else "N/A"
        print(
            f"| `{label}` | {ma['n']} | {ra['net_pct']:+.2f}% | {d_a:+.3f}% | {ma['pf']:.2f} | {ra['max_dd_pct']:.2f}% | {cap_a} || "
            f"{rn['net_pct']:+.2f}% | {d_n:+.3f}% | {mn['pf']:.2f} | {rn['max_dd_pct']:.2f}% | {cap_n} |"
        )


if __name__ == "__main__":
    main()
