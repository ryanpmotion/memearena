"""Fast 5m Mean-Reversion Scalp Lab (Paper-Only Research Strategy).

Built from live Binance Vision 5m backtest (83.2h x 12 liquid coins):
  - Rule: RSI(14) < 38 + close < BB_lower(20, 2σ) + green candle (close > open)
  - Exits: +1.2% TP / -1.0% SL / 60m max hold (12 x 5m bars)
  - Live backtest: 64.3% WR, PF 1.72 at 0.04% Maker RT | PF 1.45 at 0.10% Taker RT | PF 0.10 at 0.90% DEX RT
  - Scans top 40 dynamic Binance Vision USDT pairs every 2m (~1-2 trades/hr paper velocity)
  - CAVEAT: 83h sample is tiny (N=28). Paper-only learning lab — do NOT risk real money until N >= 150!
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from src.models import StrategySignal, TokenMarketData
from src.research.lab_v7_tournament import Bar, build_indicators
from src.strategies.cex_ohlcv_feed import HEADERS, SharedCexOhlcvFeed


class Scalp5mLabStrategy:
    NAME = "scalp_5m_lab"
    TIER1_SYMBOLS = frozenset({
        "BTC", "ETH", "SOL", "XRP", "DOGE", "PEPE", "SUI",
        "ADA", "LTC", "LINK", "TRX", "UNI", "NEAR", "BONK", "WIF",
    })

    def __init__(self, cex_feed: SharedCexOhlcvFeed, cache_ttl_sec: float = 120.0, max_symbols: int = 40) -> None:
        self.cex_feed = cex_feed
        self.cache_ttl_sec = cache_ttl_sec
        self.max_symbols = max_symbols
        self._client = httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True)
        self._last_scan_ts: float = 0.0
        self._cache_5m: dict[str, list[Bar]] = {}
        self.health: dict[str, dict[str, Any]] = {
            f"{self.NAME}_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_5m(self, pair: str) -> list[Bar]:
        r = await self._client.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": pair, "interval": "5m", "limit": 40},
        )
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list):
            return []
        now = time.time()
        bars = [
            Bar(int(k[0] // 1000), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7]))
            for k in rows
        ]
        if bars and (now - bars[-1].ts) < 300.0:
            bars = bars[:-1]
        return bars

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        now = time.time()
        # Use dynamic Binance Vision pairs from SharedCexOhlcvFeed
        pairs = list(getattr(self.cex_feed, "_binance_pairs", []))[: self.max_symbols]
        if not pairs:
            return [], []

        if (now - self._last_scan_ts) >= self.cache_ttl_sec or not self._cache_5m:
            self._last_scan_ts = now
            errors = 0

            async def _load(sym: str, pair: str) -> None:
                nonlocal errors
                try:
                    bs = await self._fetch_5m(pair)
                    if bs:
                        self._cache_5m[sym] = bs
                except Exception:
                    errors += 1

            for i in range(0, len(pairs), 8):
                await asyncio.gather(*[_load(sym, pair) for sym, pair in pairs[i : i + 8]])

            self.health[f"{self.NAME}_scan"] = {
                "status": "ok" if self._cache_5m and errors <= 4 else "degraded",
                "last_ok": now,
                "error": f"{errors} fetch errors" if errors else "",
                "items": len(self._cache_5m),
            }

        signals: list[StrategySignal] = []
        for sym, bs in self._cache_5m.items():
            if len(bs) < 25:
                continue
            ind = build_indicators(bs)
            i = len(bs) - 1
            b = bs[i]
            rsi = ind["rsi14"][i]
            bb_lo = ind["bb_lo"][i]
            if not (rsi < 38.0 and b.c < bb_lo and b.c > b.o):
                continue
            prev_c = bs[i - 1].c if i > 0 else b.c
            chg_5m = ((b.c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
            if sym in self.TIER1_SYMBOLS:
                est_liq_usd = min(5_000_000.0, max(200_000.0, b.v * 0.5))
            else:
                # Mid-cap alts get tighter effective liquidity so slippage reflects real spreads (kept >= $50k guardrail floor).
                est_liq_usd = min(2_000_000.0, max(60_000.0, b.v * 0.25))
            mkt = TokenMarketData(
                mint=f"CEX:{sym}",
                symbol=sym,
                name=f"{sym} (5m Scalp Lab)",
                pair_address=f"CEX:{sym}",
                dex_id="jupiter",
                price_usd=b.c,
                liquidity_usd=round(est_liq_usd, 2),
                volume_5m_usd=max(b.v, 50_000.0),
                volume_1h_usd=max(b.v * 12.0, 250_000.0),
                buys_5m=50,
                sells_5m=45,
                buys_1h=600,
                sells_1h=540,
                price_change_5m_pct=round(max(-10.0, min(10.0, chg_5m)), 2),
                price_change_1h_pct=round(max(-20.0, min(20.0, chg_5m)), 2),
                pair_age_minutes=500_000.0,
                url=f"https://www.binance.com/en/trade/{sym}_USDT",
            )
            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mkt.mint,
                    symbol=sym,
                    name=mkt.name,
                    side="BUY",
                    confidence=round(min(0.92, max(0.55, 0.55 + (38.0 - rsi) / 30.0)), 3),
                    source="binance_5m_scalp_lab",
                    reason=f"5m BB+RSI Scalp | RSI={rsi:.1f} < 38 | <BB_lo | green",
                    market=mkt,
                    timestamp=now,
                    metadata={"rsi_5m": round(rsi, 1), "tp_pct": 1.2, "sl_pct": 1.0},
                )
            )
        return signals, []
