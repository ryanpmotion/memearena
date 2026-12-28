from __future__ import annotations

import time
from typing import Any

import httpx

from src.market.live_data import USER_AGENT

LOW_FEE_DEXES = ("raydium", "orca", "meteora")
EXCLUDED_BASE_SYMBOLS = frozenset({
    # Majors / stables / wrapped assets
    "SOL", "WSOL", "USDC", "USDT", "WBTC", "CBBTC", "ETH", "WETH", "RNDR", "RENDER",
    # Liquid staking tokens (LSTs) — trigger RugCheck DANGER & aren't meme swings
    "JITOSOL", "MSOL", "BSOL", "JUPSOL", "BONKSOL", "DSOL", "INF", "STSOL", "HSOL",
    "VSOL", "PSOL", "BNSOL",
    # Protocol / DEX governance tokens (treasury/vesting wallets trip concentration gates)
    "JUP", "RAY", "ORCA", "JLP", "ORE", "JTO", "PYTH",
})
GECKO_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json;version=20230203",
}


class SharedOhlcv1hClient:
    """Shared polite 1h OHLCV cache for liquid Solana pools (zero duplicate API calls)."""

    def __init__(self, cache_ttl: float = 2700.0, pool_ttl: float = 1800.0) -> None:
        self.cache_ttl = cache_ttl
        self.pool_ttl = pool_ttl
        self._client = httpx.AsyncClient(
            timeout=10.0,
            headers=GECKO_HEADERS,
            follow_redirects=True,
        )
        self._ohlcv_cache: dict[str, tuple[float, list[list[float]]]] = {}
        self._pool_cache_ts: float = 0.0
        self._pool_cache: dict[str, str] = {}
        self._backoff_until: float = 0.0
        self._last_net_fetch_ts: float = 0.0
        self.health: dict[str, Any] = {
            "status": "idle",
            "last_ok": 0.0,
            "error": "",
            "items": 0,
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def discover_liquid_pools(self, min_lp: float = 100_000.0) -> dict[str, str]:
        """Discover established liquid Raydium/Orca/Meteora pools (mint -> pair_address)."""
        now = time.time()
        if self._pool_cache and (now - self._pool_cache_ts) < self.pool_ttl:
            return dict(self._pool_cache)

        pool_map: dict[str, str] = {}
        best_liq: dict[str, float] = {}
        queries = (
            "BONK", "WIF", "POPCAT", "FARTCOIN", "BOME", "MEW",
            "TRUMP", "GOAT", "SPX", "GRIFFAIN", "CHILLGUY", "PIPPIN", "SOLC",
            "raydium", "orca", "meteora",
        )
        for q in queries:
            try:
                r = await self._client.get(
                    "https://api.dexscreener.com/latest/dex/search",
                    params={"q": q},
                )
                if r.status_code != 200:
                    continue
                for p in (r.json().get("pairs") or []):
                    if str(p.get("chainId", "")).lower() != "solana":
                        continue
                    dex = str(p.get("dexId") or "").lower()
                    if not any(d in dex for d in LOW_FEE_DEXES):
                        continue
                    quote_sym = str((p.get("quoteToken") or {}).get("symbol") or "").upper()
                    if quote_sym not in ("SOL", "WSOL", "USDC", "USDT"):
                        continue
                    base_sym = str((p.get("baseToken") or {}).get("symbol") or "").upper()
                    if base_sym in EXCLUDED_BASE_SYMBOLS:
                        continue
                    liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
                    if liq < min_lp:
                        continue
                    mint = str((p.get("baseToken") or {}).get("address") or "").strip()
                    pair_addr = str(p.get("pairAddress") or "").strip()
                    if len(mint) >= 32 and len(pair_addr) >= 32 and liq > best_liq.get(mint, 0.0):
                        best_liq[mint] = liq
                        pool_map[mint] = pair_addr
            except Exception:
                continue

        if pool_map:
            self._pool_cache = pool_map
            self._pool_cache_ts = now
        return dict(self._pool_cache)

    async def get_1h_candles(
        self,
        pair_address: str,
        allow_network: bool = True,
        limit: int = 40,
    ) -> tuple[list[list[float]], bool]:
        """Return (candles oldest->newest [ts, o, h, l, c, v], used_network)."""
        now = time.time()
        cached = self._ohlcv_cache.get(pair_address)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1], False
        if not allow_network or now < self._backoff_until:
            return (cached[1] if cached else []), False
        # Polite minimum gap between GeckoTerminal calls (~5 calls/min max to avoid 429s)
        if (now - self._last_net_fetch_ts) < 12.0:
            return (cached[1] if cached else []), False
        self._last_net_fetch_ts = now
        try:
            r = await self._client.get(
                f"https://api.geckoterminal.com/api/v2/networks/solana/pools/{pair_address}/ohlcv/hour",
                params={"aggregate": 1, "limit": limit},
            )
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                try:
                    cooldown = max(120.0, float(retry_after)) if retry_after else 180.0
                except ValueError:
                    cooldown = 180.0
                self._backoff_until = now + cooldown
                self.health["status"] = "degraded"
                self.health["error"] = f"HTTP 429 (backing off {int(cooldown)}s)"
                return (cached[1] if cached else []), True
            if r.status_code != 200:
                self.health["status"] = "degraded"
                self.health["error"] = f"HTTP {r.status_code}"
                return (cached[1] if cached else []), True
            rows = (((r.json().get("data") or {}).get("attributes") or {}).get("ohlcv_list") or [])
            candles = list(reversed(rows))
            if candles:
                self._ohlcv_cache[pair_address] = (now, candles)
            self._backoff_until = 0.0
            self.health["status"] = "ok"
            self.health["last_ok"] = now
            self.health["error"] = ""
            self.health["items"] = len(self._ohlcv_cache)
            return candles, True
        except Exception as exc:
            self.health["status"] = "degraded"
            self.health["error"] = str(exc)[:120]
            return (cached[1] if cached else []), True
