"""Lab v10 — Deep Grid & Outlier-Stripped Validation for Extreme Mean-Reversion.

Tests parameter stability (IS vs OOS, ExTop2 PF, Max DD) for the two Lab v9 winners:
  1. `SHORT_RSI_4h_BEAR` — Short overbought relief rallies during SOL BEAR regime
  2. `LONG_CrashBounce_1h` — Buy extreme 1h capitulation hammers (RSI + <BB_lo + vol spike)

Saves full results to data/lab_v10_results.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.research.lab_v7_tournament import (
    Bar,
    build_indicators,
    build_sol_regime_map,
    load_history,
    resample_4h,
)

OUT_PATH = Path("data/lab_v10_results.json")


def eval_strategy(
    dataset: dict[str, list[Bar]],
    sol_regime: dict[int, str],
    entry_fn,
    exit_fn,
    *,
    side: int,
    fee_rt: float = 0.0030,
    sl_pct: float = 0.10,
    max_hold: int = 30,
    notional: float = 12.0,
) -> dict[str, Any]:
    trades: list[dict[str, Any]] = []
    for sym, bars in dataset.items():
        if len(bars) < 220:
            continue
        ts0, ts1 = bars[0].ts, bars[-1].ts
        mid_ts = ts0 + (ts1 - ts0) * 0.5
        ind = build_indicators(bars)
        in_pos = False
        e_i = 0
        e_px = 0.0
        stop_px = 0.0
        cool = 0
        for i in range(205, len(bars) - 1):
            b = bars[i]
            reg = sol_regime.get(b.ts) or sol_regime.get((b.ts // 3600) * 3600) or "CHOP"
            if in_pos:
                held = i - e_i
                stopped = (b.l <= stop_px) if side == 1 else (b.h >= stop_px)
                xp = (min(b.o, stop_px) if side == 1 else max(b.o, stop_px)) if stopped else b.c
                if stopped or exit_fn(bars, ind, i, reg, held) or held >= max_hold:
                    raw_ret = side * ((xp - e_px) / e_px)
                    net_ret = raw_ret - fee_rt
                    trades.append({
                        "sym": sym,
                        "ts": bars[e_i].ts,
                        "exit_ts": b.ts,
                        "net_usd": notional * net_ret,
                        "net_ret": net_ret,
                        "split": "IS" if bars[e_i].ts < mid_ts else "OOS",
                    })
                    in_pos = False
                    cool = i + 2
                continue
            if i < cool:
                continue
            if entry_fn(bars, ind, i, reg):
                in_pos = True
                e_i = i
                e_px = b.c
                stop_px = e_px * (1.0 - sl_pct) if side == 1 else e_px * (1.0 + sl_pct)

    if not trades:
        return {"n": 0, "net": 0.0, "pf": 0.0, "ex2_pf": 0.0, "wr": 0.0, "is_net": 0.0, "oos_net": 0.0}

    def _pf(rows: list[dict[str, Any]]) -> float:
        gw = sum(r["net_usd"] for r in rows if r["net_usd"] > 0)
        gl = sum(abs(r["net_usd"]) for r in rows if r["net_usd"] <= 0)
        return (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)

    net = sum(r["net_usd"] for r in trades)
    wr = 100.0 * sum(1 for r in trades if r["net_usd"] > 0) / len(trades)
    is_rows = [r for r in trades if r["split"] == "IS"]
    oos_rows = [r for r in trades if r["split"] == "OOS"]
    ex2 = sorted(trades, key=lambda r: r["net_usd"], reverse=True)[2:]
    return {
        "n": len(trades),
        "wr": round(wr, 1),
        "net": round(net, 2),
        "pf": round(_pf(trades), 2),
        "ex2_pf": round(_pf(ex2), 2),
        "ex2_net": round(sum(r["net_usd"] for r in ex2), 2),
        "is_net": round(sum(r["net_usd"] for r in is_rows), 2),
        "is_pf": round(_pf(is_rows), 2),
        "oos_net": round(sum(r["net_usd"] for r in oos_rows), 2),
        "oos_pf": round(_pf(oos_rows), 2),
    }


def main() -> None:
    data_1h = load_history()
    data_4h = {s: resample_4h(bs) for s, bs in data_1h.items()}
    sol_regime = build_sol_regime_map(data_1h["SOL"])

    print("=== 1. SHORT_RSI_4h_BEAR GRID (0.10% Perp Maker RT, $12 notional) ===")
    short_rows = []
    for er in (62.0, 65.0, 68.0):
        for xr in (38.0, 42.0, 46.0):
            for sl in (0.10, 0.12, 0.15):
                r = eval_strategy(
                    data_4h, sol_regime,
                    lambda bs, ind, i, reg, er=er: reg == "BEAR" and ind["rsi14"][i - 1] > er and ind["rsi14"][i] < ind["rsi14"][i - 1] - 1.0,
                    lambda bs, ind, i, reg, held, xr=xr: ind["rsi14"][i] <= xr or reg == "BULL",
                    side=-1, fee_rt=0.0010, sl_pct=sl, max_hold=24, notional=12.0,
                )
                label = f"S_RSI{int(er)}_x{int(xr)}_sl{int(sl*100)}"
                row = {"label": label, "er": er, "xr": xr, "sl": sl, **r}
                short_rows.append(row)
    short_rows.sort(key=lambda x: (x["ex2_pf"], x["pf"], x["net"]), reverse=True)
    for row in short_rows[:8]:
        print(f"  {row['label']:18s} | N={row['n']:3d} | WR={row['wr']:4.1f}% | Net=${row['net']:+6.2f} | PF={row['pf']:4.2f} | Ex2PF={row['ex2_pf']:4.2f} (${row['ex2_net']:+5.2f}) | IS=${row['is_net']:+5.2f} ({row['is_pf']:4.2f}) | OOS=${row['oos_net']:+5.2f} ({row['oos_pf']:4.2f})")

    print("\n=== 2. LONG_CrashBounce_1h GRID (0.30% Maker RT, $12 notional) ===")
    cb_rows = []
    for er in (22.0, 24.0, 26.0, 28.0):
        for vm in (1.3, 1.6, 2.0):
            for reg_mode in ("ALL", "notBEAR"):
                for sl in (0.08, 0.12):
                    r = eval_strategy(
                        data_1h, sol_regime,
                        lambda bs, ind, i, reg, er=er, vm=vm, rm=reg_mode: (
                            (rm == "ALL" or reg != "BEAR")
                            and ind["rsi14"][i] < er
                            and bs[i].c < ind["bb_lo"][i]
                            and bs[i].c > bs[i].o
                            and bs[i].v > vm * max(ind["vol_sma20"][i], 1e-9)
                        ),
                        lambda bs, ind, i, reg, held: ind["rsi14"][i] >= 55.0 or bs[i].c >= ind["bb_mid"][i],
                        side=1, fee_rt=0.0030, sl_pct=sl, max_hold=36, notional=12.0,
                    )
                    label = f"CB_r{int(er)}_v{vm:.1f}_{reg_mode}_sl{int(sl*100)}"
                    row = {"label": label, "er": er, "vm": vm, "reg_mode": reg_mode, "sl": sl, **r}
                    cb_rows.append(row)
    cb_rows.sort(key=lambda x: (x["ex2_pf"] if x["n"] >= 20 else 0.0, x["pf"], x["net"]), reverse=True)
    for row in cb_rows[:10]:
        print(f"  {row['label']:24s} | N={row['n']:3d} | WR={row['wr']:4.1f}% | Net=${row['net']:+6.2f} | PF={row['pf']:4.2f} | Ex2PF={row['ex2_pf']:4.2f} (${row['ex2_net']:+5.2f}) | IS=${row['is_net']:+5.2f} ({row['is_pf']:4.2f}) | OOS=${row['oos_net']:+5.2f} ({row['oos_pf']:4.2f})")

    OUT_PATH.write_text(json.dumps({"short_rsi_4h_bear": short_rows[:15], "long_crash_bounce_1h": cb_rows[:15]}, indent=2))
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
