"""Free, keyless Hyperliquid derivatives feed (funding rates, open interest, mark price).

Single POST request to `https://api.hyperliquid.xyz/info` (`{"type": "metaAndAssetCtxs"}`)
returns live hourly funding rates, open interest, mark price, and 24h notional volume
for all ~235 perpetual markets with zero API key or rate-limit quota burn.

Used initially for forward-logging funding/OI context alongside every Arena signal
(no hard trade filtering until live forward data validates an edge — zero curve-fitting).
"""
from __future__ import annotations

import time
from typing import Any

import httpx

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


class HyperliquidFeed:
    def __init__(self, cache_ttl_seconds: float = 300.0) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = httpx.AsyncClient(
            timeout=12.0,
            headers={"Content-Type": "application/json", "User-Agent": "MemeArena/1.0"},
        )
        self._last_fetch_ts: float = 0.0
        self._markets: dict[str, dict[str, float]] = {}
        self.health: dict[str, Any] = {
            "status": "idle",
            "last_ok": 0.0,
            "error": "",
            "markets": 0,
        }

    async def close(self) -> None:
        await self._client.aclose()

    def parse_response(self, payload: Any) -> dict[str, dict[str, float]]:
        """Parse `[meta, assetCtxs]` response into normalized per-symbol context dict."""
        if not isinstance(payload, list) or len(payload) < 2:
            return {}
        meta, ctxs = payload[0], payload[1]
        universe = (meta or {}).get("universe") if isinstance(meta, dict) else []
        if not isinstance(universe, list) or not isinstance(ctxs, list):
            return {}
        parsed: dict[str, dict[str, float]] = {}
        for u, c in zip(universe, ctxs):
            if not isinstance(u, dict) or not isinstance(c, dict):
                continue
            name = str(u.get("name") or "").strip()
            if not name:
                continue
            try:
                funding = float(c.get("funding") or 0.0)
                oi_units = float(c.get("openInterest") or 0.0)
                mark_px = float(c.get("markPx") or 0.0)
                day_vlm = float(c.get("dayNtlVlm") or 0.0)
            except (TypeError, ValueError):
                continue
            oi_usd = oi_units * mark_px if mark_px > 0 else 0.0
            parsed[name.upper()] = {
                "funding_rate_1h": funding,
                "funding_apr_pct": round(funding * 24.0 * 365.0 * 100.0, 2),
                "open_interest_usd": round(oi_usd, 2),
                "mark_px": mark_px,
                "day_ntl_vlm_usd": round(day_vlm, 2),
            }
        return parsed

    async def ensure_fresh(self) -> None:
        now = time.time()
        if self._markets and (now - self._last_fetch_ts) < self.cache_ttl_seconds:
            return
        self._last_fetch_ts = now
        try:
            r = await self._client.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
            r.raise_for_status()
            parsed = self.parse_response(r.json())
            if parsed:
                self._markets = parsed
                self.health = {
                    "status": "ok",
                    "last_ok": now,
                    "error": "",
                    "markets": len(parsed),
                }
        except Exception as exc:
            self.health = {
                "status": "degraded",
                "last_ok": self.health.get("last_ok", 0.0),
                "error": str(exc)[:140],
                "markets": len(self._markets),
            }

    def get_ctx(self, symbol: str) -> dict[str, float] | None:
        """Lookup symbol with Hyperliquid `k`-prefix normalization (e.g. PEPE -> kPEPE)."""
        s = str(symbol or "").upper().replace("CEX:", "").strip()
        if not s:
            return None
        for key in (s, f"K{s}", f"1000{s}"):
            if key in self._markets:
                return self._markets[key]
        return None
