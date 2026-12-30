"""Arena v8 Live Strategies — Proven 208-Day Regime-Adaptive Champions.

Directly implements the 3 promoted strategies from Lab v7 & v8
(27 assets, 208.2 days, 130,774 real 1h bars, zero lookahead, ExTop2 > 0):
  1. `donch_kc_4h`  — BULL-only 4h Donchian/KC Breakout (PF 1.56 DEX / 2.00 Limit)
  2. `rsi_swing_4h` — notBEAR 4h RSI(14) Oversold Swing (PF 1.32 DEX / 1.73 Limit)
  3. `nfi_bull_1h`  — BULL-only NFI Multi-Filter Dip Reclaim (PF 1.72 DEX / 2.42 Limit, 81% WR)
"""
from __future__ import annotations

import time
from typing import Any

from src.models import StrategySignal, TokenMarketData
from src.research.lab_v7_tournament import Bar, build_indicators
from src.strategies.cex_ohlcv_feed import SharedCexOhlcvFeed


def _build_market(symbol: str, bar: Bar, bars: list[Bar]) -> TokenMarketData:
    prev_c = bars[-2].c if len(bars) >= 2 else bar.c
    chg_pct = ((bar.c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
    vol_1h = bar.v if len(bars) < 4 else sum(b.v for b in bars[-1:])
    return TokenMarketData(
        mint=f"CEX:{symbol}",
        symbol=symbol,
        name=f"{symbol} (Spot/Perp)",
        pair_address=f"CEX:{symbol}",
        dex_id="jupiter",  # low-fee tier (0.25% swap / 0.10% limit simulated)
        price_usd=bar.c,
        liquidity_usd=5_000_000.0,  # liquid Tier-1/2 market
        volume_5m_usd=max(vol_1h / 12.0, 50_000.0),
        volume_1h_usd=max(vol_1h, 250_000.0),
        buys_5m=50,
        sells_5m=45,
        buys_1h=600,
        sells_1h=540,
        price_change_5m_pct=round(max(-10.0, min(10.0, chg_pct / 4.0)), 2),
        price_change_1h_pct=round(chg_pct, 2),
        pair_age_minutes=500_000.0,
        url=f"https://www.binance.com/en/trade/{symbol}_USDT",
    )


class _BaseChampionStrategy:
    NAME: str = "base"
    TIMEFRAME: str = "4h"

    def __init__(self, feed: SharedCexOhlcvFeed) -> None:
        self.feed = feed
        self.health: dict[str, dict[str, Any]] = {
            f"{self.NAME}_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        pass

    def _evaluate(
        self, bars: list[Bar], ind: dict[str, list[float]], i: int, regime: str
    ) -> tuple[bool, bool, float, str, dict[str, Any]]:
        raise NotImplementedError

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        now = time.time()
        await self.feed.ensure_fresh()
        regime = self.feed.sol_regime
        symbols = self.feed.all_symbols()
        signals: list[StrategySignal] = []
        evaluated = 0
        min_bars = 210

        for sym in symbols:
            bars = self.feed.get_4h(sym) if self.TIMEFRAME == "4h" else self.feed.get_1h(sym)
            if len(bars) < min_bars:
                continue
            evaluated += 1
            if hasattr(self.feed, "get_indicators"):
                ind = self.feed.get_indicators(self.TIMEFRAME, sym, bars)
            else:
                ind = build_indicators(bars)
            i = len(bars) - 1
            buy, sell, conf, reason, meta = self._evaluate(bars, ind, i, regime)
            if not buy and not sell:
                continue
            mkt = _build_market(sym, bars[i], bars)
            if sell:
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mkt.mint,
                        symbol=sym,
                        name=mkt.name,
                        side="SELL",
                        confidence=0.85,
                        source=f"cex_{self.TIMEFRAME}_{self.NAME}",
                        reason=reason,
                        market=mkt,
                        timestamp=now,
                        metadata={**meta, "regime": regime},
                    )
                )
            elif buy:
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mkt.mint,
                        symbol=sym,
                        name=mkt.name,
                        side="BUY",
                        confidence=round(conf, 3),
                        source=f"cex_{self.TIMEFRAME}_{self.NAME}",
                        reason=reason,
                        market=mkt,
                        timestamp=now,
                        metadata={**meta, "regime": regime},
                    )
                )

        self.health[f"{self.NAME}_scan"] = {
            "status": "ok",
            "last_ok": now,
            "error": "",
            "items": evaluated,
        }
        return signals, []


class DonchKc4hStrategy(_BaseChampionStrategy):
    """Lab v8 #1 Champion: BULL-only 4h Donchian/KC Breakout (PF 1.56 DEX / 2.00 Limit)."""

    NAME = "donch_kc_4h"
    TIMEFRAME = "4h"

    def _evaluate(
        self, bs: list[Bar], ind: dict[str, list[float]], i: int, regime: str
    ) -> tuple[bool, bool, float, str, dict[str, Any]]:
        buy = (
            regime == "BULL"
            and ind["ema20"][i] > ind["ema50"][i]
            and bs[i].c > ind["ema200"][i]
            and ind["adx14"][i] > 22.0
            and ind["pdi14"][i] > ind["mdi14"][i]
            and bs[i].c > ind["donch_hi20"][i]
            and bs[i].c > ind["kc_up"][i]
        )
        sell = (regime == "BEAR") or (bs[i].c < ind["donch_lo10"][i])
        atr_pct = (ind["atr14"][i] / max(bs[i].c, 1e-12)) * 100.0
        reason = (
            f"4h Donch/KC Breakout | {regime} | ADX={ind['adx14'][i]:.1f} | ATR={atr_pct:.1f}%"
            if buy
            else f"Donch/KC exit | {regime} | close<DonchLo10={bs[i].c < ind['donch_lo10'][i]}"
        )
        conf = min(0.95, max(0.55, 0.55 + (ind["adx14"][i] - 22.0) / 50.0))
        return buy, sell, conf, reason, {"adx": round(ind["adx14"][i], 1), "atr_pct": round(atr_pct, 2)}


class RsiSwing4hStrategy(_BaseChampionStrategy):
    """Lab v8 #2 Champion: notBEAR 4h RSI(14) Oversold Swing (PF 1.32 DEX / 1.73 Limit)."""

    NAME = "rsi_swing_4h"
    TIMEFRAME = "4h"

    def _evaluate(
        self, bs: list[Bar], ind: dict[str, list[float]], i: int, regime: str
    ) -> tuple[bool, bool, float, str, dict[str, Any]]:
        prev_r = ind["rsi14"][i - 1]
        curr_r = ind["rsi14"][i]
        buy = (regime != "BEAR") and (prev_r < 38.0) and (curr_r >= prev_r + 1.5)
        sell = curr_r >= 62.0
        reason = (
            f"4h RSI oversold turn | {regime} | {prev_r:.1f} -> {curr_r:.1f}"
            if buy
            else f"4h RSI swing exit | RSI={curr_r:.1f} >= 62"
        )
        conf = min(0.92, max(0.50, 0.50 + max(0.0, 38.0 - prev_r) / 30.0))
        return buy, sell, conf, reason, {"rsi": round(curr_r, 1), "prev_rsi": round(prev_r, 1)}


class NfiBull1hStrategy(_BaseChampionStrategy):
    """Lab v8 #3 Champion: BULL-only NFI Dip Reclaim (81% WR, PF 1.72 DEX / 2.42 Limit)."""

    NAME = "nfi_bull_1h"
    TIMEFRAME = "1h"

    def _evaluate(
        self, bs: list[Bar], ind: dict[str, list[float]], i: int, regime: str
    ) -> tuple[bool, bool, float, str, dict[str, Any]]:
        buy = (
            regime == "BULL"
            and bs[i].c < ind["ema26"][i] * 0.965
            and bs[i].c < ind["bb_lo"][i]
            and ind["rsi14"][i] < 36.0
            and ind["willr14"][i] < -80.0
            and (ind["ewo"][i] > -10.0 or ind["ewo"][i] > ind["ewo"][i - 1])
            and bs[i].c > bs[i].o
        )
        sell = (regime == "BEAR") or (ind["rsi14"][i] >= 62.0) or (bs[i].c >= ind["bb_mid"][i])
        reason = (
            f"1h NFI dip reclaim | {regime} | RSI={ind['rsi14'][i]:.1f} | WillR={ind['willr14'][i]:.0f}"
            if buy
            else f"NFI exit | {regime} | RSI={ind['rsi14'][i]:.1f}"
        )
        conf = 0.82
        return buy, sell, conf, reason, {"rsi": round(ind["rsi14"][i], 1), "willr": round(ind["willr14"][i], 1)}


class CrashBounce1hStrategy(_BaseChampionStrategy):
    """Lab v10 #1 Champion: ALL-regime 1h Capitulation Hammer (PF 2.42, Ex2PF 2.24, WR 65.2%)."""

    NAME = "crash_bounce_1h"
    TIMEFRAME = "1h"

    def _evaluate(
        self, bs: list[Bar], ind: dict[str, list[float]], i: int, regime: str
    ) -> tuple[bool, bool, float, str, dict[str, Any]]:
        vol_sma = max(ind["vol_sma20"][i], 1e-9)
        vol_ratio = bs[i].v / vol_sma
        buy = (
            ind["rsi14"][i] < 28.0
            and bs[i].c < ind["bb_lo"][i]
            and bs[i].c > bs[i].o
            and vol_ratio > 1.3
        )
        sell = (ind["rsi14"][i] >= 55.0) or (bs[i].c >= ind["bb_mid"][i])
        reason = (
            f"1h Crash Bounce | {regime} | RSI={ind['rsi14'][i]:.1f} | Vol={vol_ratio:.2f}x"
            if buy
            else f"CrashBounce exit | RSI={ind['rsi14'][i]:.1f} | >=BBmid={bs[i].c >= ind['bb_mid'][i]}"
        )
        conf = min(0.95, max(0.60, 0.60 + max(0.0, 28.0 - ind["rsi14"][i]) / 30.0))
        return buy, sell, conf, reason, {"rsi": round(ind["rsi14"][i], 1), "vol_ratio": round(vol_ratio, 2)}
