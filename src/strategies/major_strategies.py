"""MajorArena Live Strategies — Backtest-Validated Quant Champions + Active Lab.

Updated from 730-day (2-year) Binance Vision Lab v4 across 16 liquid majors:
  1. `donch_kc_4h_bull`          — LONG | 208d PF 2.23 | 730d PF 1.22 (BTC BULL)
  2. `donch_turtle_4h_bull`      — LONG | 208d PF 2.10 | 730d PF 1.13 (BTC BULL)
  3. `connors_rsi2_4h_bull`      — LONG | 208d PF 1.50 | WR 67.9% (BTC BULL)
  4. `ema_pullback_4h_bull`      — LONG | 208d PF 1.32 | IS+ & OOS+ (BTC BULL)
  5. `chop_squeeze_breakout_4h`  — L/S  | 730d PF 1.69 | Ex2PF 1.43 | IS+ & OOS+ (BTC CHOP)
  6. `squeeze_lab_4h_all`        — L/S  | Active higher-frequency all-regime squeeze lab (paper learning)

Note: Retired `short_ema_pb_4h_bear` after 730-day Lab v4 exposed -$9.41 (PF 0.96, MaxDD 50.8%).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.research.major_lab import Bar, build_major_indicators


@dataclass(frozen=True)
class MajorSignal:
    strategy: str
    symbol: str
    action: str       # "OPEN" | "CLOSE"
    direction: str    # "LONG" | "SHORT"
    price: float
    reason: str
    regime: str


@dataclass(frozen=True)
class MajorStrategyMeta:
    key: str
    label: str
    direction: str
    timeframe: str
    color: str
    sl_pct: float
    max_hold_hours: float
    regime_note: str
    backtest_pf: float
    backtest_ex2_pf: float
    backtest_wr: float
    backtest_net_usd: float
    backtest_dd_pct: float
    description: str


MAJOR_STRATEGY_META: dict[str, MajorStrategyMeta] = {
    "donch_kc_4h_bull": MajorStrategyMeta(
        key="donch_kc_4h_bull",
        label="4h Donchian + KC Breakout",
        direction="LONG",
        timeframe="4h",
        color="#38bdf8",
        sl_pct=0.08,
        max_hold_hours=192.0,
        regime_note="BTC BULL only",
        backtest_pf=2.23,
        backtest_ex2_pf=1.81,
        backtest_wr=40.5,
        backtest_net_usd=26.63,
        backtest_dd_pct=5.9,
        description="Institutional volatility breakout: EMA20>EMA50>EMA200, ADX>22, close>Donch(20) & KC(20,1.5). Exits below Donch(10) or BEAR.",
    ),
    "donch_turtle_4h_bull": MajorStrategyMeta(
        key="donch_turtle_4h_bull",
        label="4h Turtle Donchian 20/10",
        direction="LONG",
        timeframe="4h",
        color="#22c55e",
        sl_pct=0.08,
        max_hold_hours=192.0,
        regime_note="BTC BULL only",
        backtest_pf=2.10,
        backtest_ex2_pf=1.79,
        backtest_wr=39.4,
        backtest_net_usd=29.53,
        backtest_dd_pct=6.5,
        description="Classic CTA Turtle breakout on liquid majors: close>Donch(20) with ADX>20 in BTC BULL regime. Exits Donch(10) or BEAR.",
    ),
    "connors_rsi2_4h_bull": MajorStrategyMeta(
        key="connors_rsi2_4h_bull",
        label="4h Connors RSI(2) Dip",
        direction="LONG",
        timeframe="4h",
        color="#f59e0b",
        sl_pct=0.06,
        max_hold_hours=96.0,
        regime_note="BTC BULL only",
        backtest_pf=1.50,
        backtest_ex2_pf=1.42,
        backtest_wr=67.9,
        backtest_net_usd=8.01,
        backtest_dd_pct=4.0,
        description="Larry Connors high-WR pullback: price>EMA200 & RSI(2)<12. Exits when price reclaims SMA(5) or RSI(2)>70. Profitable IS & OOS.",
    ),
    "ema_pullback_4h_bull": MajorStrategyMeta(
        key="ema_pullback_4h_bull",
        label="4h EMA 21/55/200 Pullback",
        direction="LONG",
        timeframe="4h",
        color="#a78bfa",
        sl_pct=0.08,
        max_hold_hours=144.0,
        regime_note="BTC BULL only",
        backtest_pf=1.32,
        backtest_ex2_pf=1.05,
        backtest_wr=30.6,
        backtest_net_usd=8.32,
        backtest_dd_pct=9.2,
        description="Trend continuation entry: EMA21>55>200 stack, wick touches EMA21 and closes green above it. Profitable both IS & OOS.",
    ),
    "chop_squeeze_breakout_4h": MajorStrategyMeta(
        key="chop_squeeze_breakout_4h",
        label="4h Chop Squeeze Breakout",
        direction="BOTH",
        timeframe="4h",
        color="#14b8a6",
        sl_pct=0.06,
        max_hold_hours=144.0,
        regime_note="BTC CHOP (L/S)",
        backtest_pf=1.69,
        backtest_ex2_pf=1.43,
        backtest_wr=34.2,
        backtest_net_usd=38.15,
        backtest_dd_pct=17.4,
        description="#1 730-day Lab v4 winner (IS +$21.53, OOS +$16.62, 2x Taker PF 1.60). Fires on BB width <= p25 squeeze breakout with 1.5x volume.",
    ),
    "squeeze_lab_4h_all": MajorStrategyMeta(
        key="squeeze_lab_4h_all",
        label="4h Active Squeeze Lab",
        direction="BOTH",
        timeframe="4h",
        color="#ec4899",
        sl_pct=0.045,
        max_hold_hours=72.0,
        regime_note="ALL regimes (Paper Lab)",
        backtest_pf=1.0,
        backtest_ex2_pf=1.0,
        backtest_wr=35.0,
        backtest_net_usd=0.0,
        backtest_dd_pct=20.0,
        description="Higher-frequency all-regime paper-learning lab: BB width <= p40 squeeze breakout with 1.25x volume, tighter 4.5% SL / 72h hold.",
    ),
}


def _bb_width_and_pct(ind: dict[str, list[Any]], pct: float, lookback: int = 120) -> tuple[list[float], list[float]]:
    n = len(ind["sma20"])
    bb_w = [(ind["bb_up"][j] - ind["bb_lo"][j]) / max(ind["sma20"][j], 1e-12) for j in range(n)]
    p_arr = [0.0] * n
    for j in range(n):
        win = sorted(bb_w[max(0, j - (lookback - 1)) : j + 1])
        idx = int(pct * (len(win) - 1))
        p_arr[j] = win[idx]
    return bb_w, p_arr


def evaluate_major_signals(
    strategy_key: str,
    symbol: str,
    bars: list[Bar],
    regime: str,
    open_direction: str | None = None,
) -> MajorSignal | None:
    """Evaluate the latest completed 4h bar for one strategy & symbol."""
    if len(bars) < 210:
        return None
    ind = build_major_indicators(bars)
    i = len(bars) - 1
    b = bars[i]

    buy = False
    sell = False
    reason = ""
    meta = MAJOR_STRATEGY_META[strategy_key]

    if strategy_key == "donch_kc_4h_bull":
        buy = (
            regime == "BULL"
            and ind["ema20"][i] > ind["ema50"][i]
            and b.c > ind["ema200"][i]
            and ind["adx14"][i] > 22.0
            and ind["pdi14"][i] > ind["mdi14"][i]
            and b.c > ind["donch_hi20"][i]
            and b.c > ind["kc_up"][i]
        )
        sell = (regime == "BEAR") or (b.c < ind["donch_lo10"][i])
        reason = (
            f"Donch/KC breakout | ADX={ind['adx14'][i]:.1f} | {regime}"
            if buy
            else f"Exit Donch/KC | {regime} | <DonchLo10={b.c < ind['donch_lo10'][i]}"
        )
    elif strategy_key == "donch_turtle_4h_bull":
        buy = (
            regime == "BULL"
            and b.c > ind["donch_hi20"][i]
            and ind["adx14"][i] > 20.0
        )
        sell = (b.c < ind["donch_lo10"][i]) or (regime == "BEAR")
        reason = (
            f"Turtle 20h breakout | ADX={ind['adx14'][i]:.1f} | {regime}"
            if buy
            else f"Exit Turtle | {regime} | <DonchLo10={b.c < ind['donch_lo10'][i]}"
        )
    elif strategy_key == "connors_rsi2_4h_bull":
        buy = regime == "BULL" and b.c > ind["ema200"][i] and ind["rsi2"][i] < 12.0
        sell = b.c > ind["sma5"][i] or ind["rsi2"][i] > 70.0 or regime == "BEAR"
        reason = (
            f"Connors RSI(2)={ind['rsi2'][i]:.1f} < 12 | >EMA200"
            if buy
            else f"Exit RSI(2)={ind['rsi2'][i]:.1f} | >SMA5={b.c > ind['sma5'][i]}"
        )
    elif strategy_key == "ema_pullback_4h_bull":
        buy = (
            regime == "BULL"
            and ind["ema21"][i] > ind["ema55"][i] > ind["ema200"][i]
            and b.l <= ind["ema21"][i]
            and b.c > ind["ema21"][i]
            and b.c > b.o
        )
        sell = b.c < ind["ema55"][i] or regime == "BEAR"
        reason = (
            f"EMA21 pullback reclaim | 21>55>200 | {regime}"
            if buy
            else f"Exit EMA55 break | {regime}"
        )
    elif strategy_key == "chop_squeeze_breakout_4h":
        bb_w, bb_w_p25 = _bb_width_and_pct(ind, 0.25)
        vol_ok = b.v > 1.5 * max(ind["vol_sma20"][i], 1e-12)
        squeezed = bb_w[i - 1] <= bb_w_p25[i - 1]
        if regime == "CHOP" and squeezed and vol_ok:
            if b.c > ind["bb_up"][i]:
                return MajorSignal(
                    strategy=strategy_key,
                    symbol=symbol,
                    action="OPEN",
                    direction="LONG",
                    price=b.c,
                    reason=f"Chop Squeeze UP | BBw={bb_w[i-1]:.3f}<=p25 | vol>1.5x",
                    regime=regime,
                )
            if b.c < ind["bb_lo"][i]:
                return MajorSignal(
                    strategy=strategy_key,
                    symbol=symbol,
                    action="OPEN",
                    direction="SHORT",
                    price=b.c,
                    reason=f"Chop Squeeze DOWN | BBw={bb_w[i-1]:.3f}<=p25 | vol>1.5x",
                    regime=regime,
                )
        if open_direction == "LONG" and (b.c < ind["sma20"][i] or regime == "BEAR"):
            return MajorSignal(
                strategy=strategy_key,
                symbol=symbol,
                action="CLOSE",
                direction="LONG",
                price=b.c,
                reason=f"Exit Squeeze LONG | <SMA20={b.c < ind['sma20'][i]} | {regime}",
                regime=regime,
            )
        if open_direction == "SHORT" and (b.c > ind["sma20"][i] or regime == "BULL"):
            return MajorSignal(
                strategy=strategy_key,
                symbol=symbol,
                action="CLOSE",
                direction="SHORT",
                price=b.c,
                reason=f"Cover Squeeze SHORT | >SMA20={b.c > ind['sma20'][i]} | {regime}",
                regime=regime,
            )
        return None
    elif strategy_key == "squeeze_lab_4h_all":
        bb_w, bb_w_p40 = _bb_width_and_pct(ind, 0.40)
        vol_ok = b.v > 1.25 * max(ind["vol_sma20"][i], 1e-12)
        squeezed = bb_w[i - 1] <= bb_w_p40[i - 1]
        if squeezed and vol_ok:
            if b.c > ind["bb_up"][i]:
                return MajorSignal(
                    strategy=strategy_key,
                    symbol=symbol,
                    action="OPEN",
                    direction="LONG",
                    price=b.c,
                    reason=f"Active Squeeze UP | BBw<=p40 | vol>1.25x | {regime}",
                    regime=regime,
                )
            if b.c < ind["bb_lo"][i]:
                return MajorSignal(
                    strategy=strategy_key,
                    symbol=symbol,
                    action="OPEN",
                    direction="SHORT",
                    price=b.c,
                    reason=f"Active Squeeze DOWN | BBw<=p40 | vol>1.25x | {regime}",
                    regime=regime,
                )
        if open_direction == "LONG" and b.c < ind["sma20"][i]:
            return MajorSignal(
                strategy=strategy_key,
                symbol=symbol,
                action="CLOSE",
                direction="LONG",
                price=b.c,
                reason=f"Exit Lab LONG | <SMA20 | {regime}",
                regime=regime,
            )
        if open_direction == "SHORT" and b.c > ind["sma20"][i]:
            return MajorSignal(
                strategy=strategy_key,
                symbol=symbol,
                action="CLOSE",
                direction="SHORT",
                price=b.c,
                reason=f"Cover Lab SHORT | >SMA20 | {regime}",
                regime=regime,
            )
        return None
    else:
        return None

    if sell:
        return MajorSignal(
            strategy=strategy_key,
            symbol=symbol,
            action="CLOSE",
            direction=meta.direction,
            price=b.c,
            reason=reason,
            regime=regime,
        )
    if buy:
        return MajorSignal(
            strategy=strategy_key,
            symbol=symbol,
            action="OPEN",
            direction=meta.direction,
            price=b.c,
            reason=reason,
            regime=regime,
        )
    return None
