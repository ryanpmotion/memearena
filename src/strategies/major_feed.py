"""Dedicated Binance Vision 1h/4h OHLCV feed for MajorArena (/major).

Completely isolated from the meme-coin SharedCexOhlcvFeed so /major can track
the 16 major liquid assets + tokenized Gold (PAXG) with BTC macro regime gating.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from src.research.major_lab import (
    Bar,
    MAJOR_PAIRS,
    build_btc_regime_map,
    resample_4h,
)

HEADERS = {"User-Agent": "MajorArenaEngine/1.0", "Accept": "application/json"}


class MajorMarketFeed:
    """Cached keyless Binance Vision 1h/4h OHLCV feed for 16 major coins."""

    def __init__(self, cache_ttl_1h: float = 600.0, cache_ttl_4h: float = 1800.0) -> None:
        self.cache_ttl_1h = cache_ttl_1h
        self.cache_ttl_4h = cache_ttl_4h
        self._client = httpx.AsyncClient(timeout=12.0, headers=HEADERS, follow_redirects=True)
        self._cache_1h: dict[str, list[Bar]] = {}
        self._cache_4h: dict[str, list[Bar]] = {}
        self._ticker_cache: tuple[float, dict[str, float]] = (0.0, {})
        self._last_refresh_1h = 0.0
        self._last_refresh_4h = 0.0
        self._lock = asyncio.Lock()
        self.btc_regime: str = "CHOP"
        self.btc_price: float = 0.0
        self.paxg_price: float = 0.0
        self.health: dict[str, Any] = {
            "status": "idle",
            "last_ok": 0.0,
            "error": "",
            "items": 0,
            "btc_regime": "CHOP",
        }

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _drop_forming(bars: list[Bar], interval_sec: int, now_s: float) -> list[Bar]:
        if bars and (now_s - bars[-1].ts) < interval_sec:
            return bars[:-1]
        return bars

    async def _fetch_binance(self, pair: str, interval: str, limit: int = 300) -> list[Bar]:
        r = await self._client.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": pair, "interval": interval, "limit": limit},
        )
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list):
            return []
        bars = [
            Bar(int(k[0] // 1000), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7]))
            for k in rows
        ]
        step = 3600 if interval == "1h" else 14400
        return self._drop_forming(bars, step, time.time())

    async def ensure_fresh(self) -> None:
        now = time.time()
        need_1h = (now - self._last_refresh_1h) >= self.cache_ttl_1h or not self._cache_1h
        need_4h = (now - self._last_refresh_4h) >= self.cache_ttl_4h or not self._cache_4h
        if not need_1h and not need_4h:
            return
        async with self._lock:
            now = time.time()
            need_1h = (now - self._last_refresh_1h) >= self.cache_ttl_1h or not self._cache_1h
            need_4h = (now - self._last_refresh_4h) >= self.cache_ttl_4h or not self._cache_4h
            errors: list[str] = []

            async def _load_one(sym: str, pair: str, tf: str) -> None:
                try:
                    # Fetch 1000 1h bars for BTC so regime map & 4h resample stay rock solid
                    limit = 300 if tf == "4h" else (300 if sym == "BTC" else 240)
                    bars = await self._fetch_binance(pair, tf, limit=limit)
                    if bars:
                        if tf == "1h":
                            self._cache_1h[sym] = bars
                            if sym == "BTC":
                                self.btc_price = bars[-1].c
                            elif sym == "PAXG":
                                self.paxg_price = bars[-1].c
                        else:
                            self._cache_4h[sym] = bars
                except Exception as exc:
                    errors.append(f"{sym}/{tf}:{str(exc)[:40]}")

            tasks = []
            if need_1h:
                for sym, pair in MAJOR_PAIRS:
                    tasks.append(_load_one(sym, pair, "1h"))
            if need_4h:
                for sym, pair in MAJOR_PAIRS:
                    tasks.append(_load_one(sym, pair, "4h"))

            for i in range(0, len(tasks), 8):
                await asyncio.gather(*tasks[i : i + 8])

            if need_1h and self._cache_1h:
                self._last_refresh_1h = now
            if need_4h and self._cache_4h:
                self._last_refresh_4h = now

            if "BTC" in self._cache_1h:
                btc_bars = self._cache_1h["BTC"]
                reg_map = build_btc_regime_map(btc_bars)
                if btc_bars:
                    self.btc_regime = reg_map.get(btc_bars[-1].ts, "CHOP")

            n_items = len(self._cache_4h) or len(self._cache_1h)
            if n_items > 0:
                self.health = {
                    "status": "ok" if len(errors) <= 2 else "degraded",
                    "last_ok": now,
                    "error": "; ".join(errors[:2]),
                    "items": n_items,
                    "btc_regime": self.btc_regime,
                }
            elif errors:
                self.health = {
                    "status": "degraded",
                    "last_ok": self.health.get("last_ok", 0.0),
                    "error": "; ".join(errors[:2]),
                    "items": 0,
                    "btc_regime": self.btc_regime,
                }

    def get_1h(self, symbol: str) -> list[Bar]:
        return self._cache_1h.get(symbol, [])

    def get_4h(self, symbol: str) -> list[Bar]:
        bars = self._cache_4h.get(symbol)
        if bars:
            return bars
        b1h = self._cache_1h.get(symbol)
        return resample_4h(b1h) if b1h else []

    def symbols(self) -> list[str]:
        return sorted(set(self._cache_4h.keys()) | set(self._cache_1h.keys()))

    def latest_price(self, symbol: str) -> float:
        bs = self.get_1h(symbol) or self.get_4h(symbol)
        return bs[-1].c if bs else 0.0

    def latest_prices(self) -> dict[str, float]:
        return {sym: self.latest_price(sym) for sym in self.symbols()}

    async def fetch_live_prices(self, ttl_sec: float = 10.0) -> dict[str, float]:
        """Fetch real-time Binance Vision spot prices for all MajorArena coins in 1 call."""
        base = self.latest_prices()
        want = set(self.symbols())
        if not want:
            return base
        now = time.time()
        cached_ts, cached_map = self._ticker_cache
        if cached_map and (now - cached_ts) < ttl_sec:
            for s in want:
                if s in cached_map:
                    base[s] = cached_map[s]
            return base
        try:
            r = await self._client.get(
                "https://data-api.binance.vision/api/v3/ticker/price",
                timeout=6.0,
            )
            r.raise_for_status()
            rows = r.json()
            if isinstance(rows, list):
                fresh: dict[str, float] = {}
                for row in rows:
                    sym = str(row.get("symbol") or "").upper()
                    if not sym.endswith("USDT"):
                        continue
                    try:
                        px = float(row.get("price") or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if px > 0:
                        fresh[sym[:-4]] = px
                if fresh:
                    self._ticker_cache = (now, fresh)
                    for s in want:
                        if s in fresh:
                            base[s] = fresh[s]
                    if fresh.get("BTC", 0.0) > 0:
                        self.btc_price = fresh["BTC"]
                    if fresh.get("PAXG", 0.0) > 0:
                        self.paxg_price = fresh["PAXG"]
        except Exception:
            pass
        return base
