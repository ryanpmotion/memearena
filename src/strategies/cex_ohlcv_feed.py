"""Zero-429 Multi-Regime 1h/4h OHLCV Feed (Binance Vision + OKX Public API).

Replaces GeckoTerminal's throttled shared-IP 1h endpoint with the exact same
keyless, high-reliability data sources used in Lab v7 & v8 (130,774 bars,
0 HTTP 429 errors):
  - Binance Vision (`data-api.binance.vision/api/v3/klines`)
  - OKX Public (`www.okx.com/api/v5/market/candles`)

Provides completed 1h and 4h candles + SOL macro regime (`BULL` / `CHOP` / `BEAR`).
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from src.research.dataset_builder import BINANCE_SYMBOLS, OKX_INSTRUMENTS
from src.research.lab_v7_tournament import Bar, build_indicators, build_sol_regime_map

HEADERS = {"User-Agent": "MemeArenaEngine/8.0", "Accept": "application/json"}

EXCLUDED_DYNAMIC_BASES = frozenset({
    "USDC", "FDUSD", "TUSD", "USDE", "DAI", "EUR", "TRY", "BRL", "USD1", "USDP",
    "BUSD", "AEUR", "USTC", "EURI", "XUSD", "RLUSD", "PAXG", "XAUT", "WBTC",
    "WBETH", "STETH", "BNSOL", "BFUSD", "RWUSD", "FRAX", "U", "USDY", "PYUSD",
    "USDD", "SUSD", "CUSD", "KAVA", "EURC", "GUSD",
})


def filter_dynamic_binance_pairs(
    rows: list[dict[str, Any]],
    *,
    min_quote_vol_usd: float = 2_000_000.0,
    max_pairs: int = 55,
) -> list[tuple[str, str]]:
    """Select top liquid non-stable, non-leveraged ASCII USDT pairs by 24h quote volume."""
    cands: list[tuple[float, str, str]] = []
    for x in rows or []:
        if not isinstance(x, dict):
            continue
        sym = str(x.get("symbol") or "").upper().strip()
        if not sym.endswith("USDT"):
            continue
        base = sym[:-4]
        if (
            not base
            or not base.isascii()
            or base in EXCLUDED_DYNAMIC_BASES
            or base.endswith(("UP", "DOWN", "BULL", "BEAR", "USD", "B"))
        ):
            continue
        try:
            qv = float(x.get("quoteVolume") or 0.0)
            px = float(x.get("lastPrice") or 0.0)
        except (TypeError, ValueError):
            continue
        if px > 0 and qv >= min_quote_vol_usd:
            cands.append((qv, base, sym))
    cands.sort(reverse=True)
    return [(base, sym) for _, base, sym in cands[:max_pairs]]


class SharedCexOhlcvFeed:
    """Shared cached 1h & 4h OHLCV client with dynamic top-volume Binance Vision discovery."""

    def __init__(
        self,
        cache_ttl_1h: float = 600.0,
        cache_ttl_4h: float = 1800.0,
        universe_ttl: float = 21600.0,
        min_quote_vol_usd: float = 2_000_000.0,
        max_dynamic_pairs: int = 55,
    ) -> None:
        self.cache_ttl_1h = cache_ttl_1h
        self.cache_ttl_4h = cache_ttl_4h
        self.universe_ttl = universe_ttl
        self.min_quote_vol_usd = min_quote_vol_usd
        self.max_dynamic_pairs = max_dynamic_pairs
        self._client = httpx.AsyncClient(timeout=12.0, headers=HEADERS, follow_redirects=True)
        self._binance_pairs: list[tuple[str, str]] = list(BINANCE_SYMBOLS)
        self._last_universe_refresh = 0.0
        self._cache_1h: dict[str, tuple[float, list[Bar]]] = {}
        self._cache_4h: dict[str, tuple[float, list[Bar]]] = {}
        self._ind_cache: dict[tuple[str, str], tuple[int, int, dict[str, list[float]]]] = {}
        self._ticker_cache: tuple[float, dict[str, float]] = (0.0, {})
        self._last_refresh_1h = 0.0
        self._last_refresh_4h = 0.0
        self._refresh_lock = asyncio.Lock()
        self.sol_regime: str = "CHOP"
        self.health: dict[str, Any] = {
            "status": "idle",
            "last_ok": 0.0,
            "error": "",
            "items": 0,
            "regime": "CHOP",
            "universe_mode": "dynamic",
        }

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _drop_forming(bars: list[Bar], interval_sec: int, now_s: float) -> list[Bar]:
        if bars and (now_s - bars[-1].ts) < interval_sec:
            return bars[:-1]
        return bars

    async def _fetch_binance(self, pair: str, interval: str, limit: int) -> list[Bar]:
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

    async def _fetch_okx(self, inst: str, bar_str: str, limit: int) -> list[Bar]:
        r = await self._client.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": inst, "bar": bar_str, "limit": min(limit, 300)},
        )
        r.raise_for_status()
        data = r.json().get("data") or []
        bars = []
        for k in reversed(data):  # OKX returns newest -> oldest
            ts = int(int(k[0]) // 1000)
            vol_usd = float(k[7]) if len(k) > 7 and k[7] else float(k[5]) * float(k[4])
            bars.append(Bar(ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), vol_usd))
        step = 3600 if bar_str == "1H" else 14400
        return self._drop_forming(bars, step, time.time())

    async def _refresh_universe_if_needed(self, now: float) -> None:
        if self._last_universe_refresh > 0.0 and (now - self._last_universe_refresh) < self.universe_ttl:
            return
        try:
            r = await self._client.get("https://data-api.binance.vision/api/v3/ticker/24hr")
            r.raise_for_status()
            dynamic = filter_dynamic_binance_pairs(
                r.json(),
                min_quote_vol_usd=self.min_quote_vol_usd,
                max_pairs=self.max_dynamic_pairs,
            )
            if dynamic:
                merged: dict[str, str] = {}
                for sym, pair in BINANCE_SYMBOLS:
                    merged[sym] = pair
                for sym, pair in dynamic:
                    merged.setdefault(sym, pair)
                self._binance_pairs = list(merged.items())
                self._last_universe_refresh = now
        except Exception:
            # Keep previous/core baseline list on transient failure
            if self._last_universe_refresh == 0.0:
                self._last_universe_refresh = now - self.universe_ttl + 300.0

    async def ensure_fresh(self) -> None:
        """Refresh dynamic universe (6h) + 1h (10m) & 4h (30m) caches concurrently."""
        now = time.time()
        need_1h = (now - self._last_refresh_1h) >= self.cache_ttl_1h or not self._cache_1h
        need_4h = (now - self._last_refresh_4h) >= self.cache_ttl_4h or not self._cache_4h
        if not need_1h and not need_4h:
            return
        async with self._refresh_lock:
            now = time.time()
            await self._refresh_universe_if_needed(now)
            need_1h = (now - self._last_refresh_1h) >= self.cache_ttl_1h or not self._cache_1h
            need_4h = (now - self._last_refresh_4h) >= self.cache_ttl_4h or not self._cache_4h
            errors: list[str] = []

            async def _load_one(sym: str, src: str, code: str, tf: str) -> None:
                try:
                    if src == "binance":
                        bs = await self._fetch_binance(code, tf, 260 if tf == "1h" else 260)
                    else:
                        bs = await self._fetch_okx(code, "1H" if tf == "1h" else "4H", 260)
                    if bs:
                        if tf == "1h":
                            self._cache_1h[sym] = (now, bs)
                        else:
                            self._cache_4h[sym] = (now, bs)
                except Exception as exc:
                    errors.append(f"{sym}/{tf}:{str(exc)[:40]}")

            tasks = []
            if need_1h:
                for sym, pair in self._binance_pairs:
                    tasks.append(_load_one(sym, "binance", pair, "1h"))
                for sym, inst in OKX_INSTRUMENTS:
                    tasks.append(_load_one(sym, "okx", inst, "1h"))
            if need_4h:
                for sym, pair in self._binance_pairs:
                    tasks.append(_load_one(sym, "binance", pair, "4h"))
                for sym, inst in OKX_INSTRUMENTS:
                    tasks.append(_load_one(sym, "okx", inst, "4h"))

            # Polite bounded concurrency
            for i in range(0, len(tasks), 8):
                await asyncio.gather(*tasks[i : i + 8])

            if need_1h and self._cache_1h:
                self._last_refresh_1h = now
            if need_4h and self._cache_4h:
                self._last_refresh_4h = now

            if "SOL" in self._cache_1h:
                sol_bars = self._cache_1h["SOL"][1]
                reg_map = build_sol_regime_map(sol_bars)
                if sol_bars:
                    self.sol_regime = reg_map.get(sol_bars[-1].ts, "CHOP")

            n_items = len(self._cache_4h) or len(self._cache_1h)
            if n_items > 0:
                self.health = {
                    "status": "ok" if len(errors) <= 3 else "degraded",
                    "last_ok": now,
                    "error": "; ".join(errors[:2]),
                    "items": n_items,
                    "regime": self.sol_regime,
                    "universe_mode": "dynamic",
                }
            elif errors:
                self.health = {
                    "status": "degraded",
                    "last_ok": self.health.get("last_ok", 0.0),
                    "error": "; ".join(errors[:2]),
                    "items": 0,
                    "regime": self.sol_regime,
                }

    def get_1h(self, symbol: str) -> list[Bar]:
        item = self._cache_1h.get(symbol)
        return item[1] if item else []

    def get_4h(self, symbol: str) -> list[Bar]:
        item = self._cache_4h.get(symbol)
        return item[1] if item else []

    def get_indicators(self, timeframe: str, symbol: str, bars: list[Bar]) -> dict[str, list[float]]:
        """Memoize build_indicators() per (timeframe, symbol, last_bar_ts, len(bars))."""
        if not bars:
            return {}
        key = (timeframe, symbol)
        last_ts = int(bars[-1].ts)
        n = len(bars)
        cached = self._ind_cache.get(key)
        if cached is not None and cached[0] == last_ts and cached[1] == n:
            return cached[2]
        ind = build_indicators(bars)
        self._ind_cache[key] = (last_ts, n, ind)
        return ind

    def all_symbols(self) -> list[str]:
        return sorted(set(self._cache_1h.keys()) | set(self._cache_4h.keys()))

    def latest_price(self, symbol: str) -> float:
        bs = self.get_1h(symbol) or self.get_4h(symbol)
        return bs[-1].c if bs else 0.0

    async def fetch_live_prices(self, symbols: list[str], ttl_sec: float = 6.0) -> dict[str, float]:
        """Fetch real-time spot prices for open CEX positions in 1 keyless request.

        Prevents stale 10m-cached 1h candle closes from causing stop-loss gap-downs
        (e.g., -19.1% on a -12% SL) or missed intrabar SCALP_TP exits.
        """
        want = {str(s).upper().strip() for s in symbols if s}
        if not want:
            return {}
        now = time.time()
        cached_ts, cached_map = self._ticker_cache
        if cached_map and (now - cached_ts) < ttl_sec:
            return {s: cached_map[s] for s in want if s in cached_map}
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
                    return {s: fresh[s] for s in want if s in fresh}
        except Exception:
            pass
        return {s: cached_map[s] for s in want if s in cached_map}
