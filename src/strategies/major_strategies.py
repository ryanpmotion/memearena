"""MajorArena Live Strategies — Backtest-Validated 208-Day Quant Champions.

All 5 strategies were validated on 16 real Binance Vision majors (208.3 days,
BULL 30.6% | CHOP 28.2% | BEAR 41.2%, zero lookahead, SL-first, Ex-Top-2 > 1.0):
  1. `donch_kc_4h_bull`     — LONG  | PF 2.23 | Ex2PF 1.81 | MaxDD 5.9%
  2. `donch_turtle_4h_bull` — LONG  | PF 2.10 | Ex2PF 1.79 | MaxDD 6.5%
  3. `connors_rsi2_4h_bull` — LONG  | PF 1.50 | Ex2PF 1.42 | WR 67.9% | IS+ & OOS+
  4. `ema_pullback_4h_bull` — LONG  | PF 1.32 | Ex2PF 1.05 | IS+ & OOS+
  5. `short_ema_pb_4h_bear` — SHORT | PF 1.35 | Ex2PF 1.22 | OOS +$19.13 (BEAR alpha)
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
    "short_ema_pb_4h_bear": MajorStrategyMeta(
        key="short_ema_pb_4h_bear",
        label="4h Bear EMA Pullback Short",
        direction="SHORT",
        timeframe="4h",
        color="#f43f5e",
        sl_pct=0.08,
        max_hold_hours=144.0,
        regime_note="BTC BEAR only (Perp)",
        backtest_pf=1.35,
        backtest_ex2_pf=1.22,
        backtest_wr=29.4,
        backtest_net_usd=14.31,
        backtest_dd_pct=13.9,
        description="Two-sided BEAR alpha (perpetuals): EMA21<55<200, rally rejects EMA21 red. Keeps arena earning during crypto bear regimes.",
    ),
}


def evaluate_major_signals(
    strategy_key: str,
    symbol: str,
    bars: list[Bar],
    regime: str,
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
    elif strategy_key == "short_ema_pb_4h_bear":
        buy = (
            regime == "BEAR"
            and ind["ema21"][i] < ind["ema55"][i] < ind["ema200"][i]
            and b.h >= ind["ema21"][i]
            and b.c < ind["ema21"][i]
            and b.c < b.o
        )
        sell = b.c > ind["ema55"][i] or regime == "BULL"
        reason = (
            f"SHORT EMA21 rejection | 21<55<200 | {regime}"
            if buy
            else f"Cover SHORT | >EMA55={b.c > ind['ema55'][i]} | {regime}"
        )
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
