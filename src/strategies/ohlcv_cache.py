from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from src.config import DATA_DIR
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
DEFAULT_CACHE_PATH = DATA_DIR / "ohlcv_1h_cache.json"


def completed_1h_candles(
    candles: list[list[float]],
    now: float | None = None,
) -> list[list[float]]:
    """Drop an in-progress current-hour GeckoTerminal candle so live signals match backtests.

    GeckoTerminal returns Unix-second timestamps for the bar OPEN time, so any candle
    with `0 <= (now - open_ts) < 3600` is still forming (its volume is severely understated,
    which blinds volume-confirmed strategies like pb_reclaim for the first 45m of every hour).
    """
    if not candles:
        return candles
    now_ts = time.time() if now is None else now
    last_ts = float(candles[-1][0])
    # Only drop when timestamp looks like a real Unix epoch in seconds (> year 2020)
    if last_ts > 1_577_836_800 and 0.0 <= (now_ts - last_ts) < 3600.0:
        return candles[:-1]
    return candles


class SharedOhlcv1hClient:
    """Shared polite 1h OHLCV cache for liquid Solana pools (zero duplicate API calls)."""

    def __init__(
        self,
        cache_ttl: float = 2700.0,
        pool_ttl: float = 1800.0,
        cache_path: Path | None = DEFAULT_CACHE_PATH,
    ) -> None:
        self.cache_ttl = cache_ttl
        self.pool_ttl = pool_ttl
        self.cache_path = cache_path
        self._client = httpx.AsyncClient(
            timeout=10.0,
            headers=GECKO_HEADERS,
            follow_redirects=True,
        )
        self._ohlcv_cache: dict[str, tuple[float, list[list[float]]]] = {}
        self._pool_cache_ts: float = 0.0
        self._pool_cache: dict[str, str] = {}
        self._backoff_until: float = 0.0
        self._consecutive_429: int = 0
        self._last_net_fetch_ts: float = 0.0
        self.health: dict[str, Any] = {
            "status": "idle",
            "last_ok": 0.0,
            "error": "",
            "items": 0,
        }
        self._load_cache_from_disk()

    def _load_cache_from_disk(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            now = time.time()
            loaded = 0
            for pair_addr, entry in (raw.get("ohlcv") or {}).items():
                ts = float(entry.get("ts") or 0.0)
                candles = entry.get("candles") or []
                if candles and (now - ts) < 21_600.0:  # keep up to 6h across restarts
                    self._ohlcv_cache[str(pair_addr)] = (ts, candles)
                    loaded += 1
            if loaded:
                self.health["items"] = loaded
                self.health["status"] = "ok"
        except Exception:
            pass

    def _save_cache_to_disk(self) -> None:
        if self.cache_path is None:
            return
        try:
            now = time.time()
            # Keep freshest 100 pools under 6h old
            fresh = sorted(
                ((pa, ts, cs) for pa, (ts, cs) in self._ohlcv_cache.items() if cs and (now - ts) < 21_600.0),
                key=lambda x: x[1],
                reverse=True,
            )[:100]
            payload = {"ohlcv": {pa: {"ts": ts, "candles": cs} for pa, ts, cs in fresh}}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    async def close(self) -> None:
        self._save_cache_to_disk()
        await self._client.aclose()

    def _register_pair(
        self,
        p: dict[str, Any],
        min_lp: float,
        pool_map: dict[str, str],
        best_score: dict[str, tuple[float, float]],
    ) -> None:
        if str(p.get("chainId", "")).lower() != "solana":
            return
        dex = str(p.get("dexId") or "").lower()
        if not any(d in dex for d in LOW_FEE_DEXES):
            return
        quote_sym = str((p.get("quoteToken") or {}).get("symbol") or "").upper()
        if quote_sym not in ("SOL", "WSOL", "USDC", "USDT"):
            return
        base_sym = str((p.get("baseToken") or {}).get("symbol") or "").upper()
        if base_sym in EXCLUDED_BASE_SYMBOLS:
            return
        liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
        if liq < min_lp:
            return
        vol_1h = float((p.get("volume") or {}).get("h1") or 0.0)
        mint = str((p.get("baseToken") or {}).get("address") or "").strip()
        pair_addr = str(p.get("pairAddress") or "").strip()
        if len(mint) < 32 or len(pair_addr) < 32:
            return
        score = (vol_1h, liq)
        if score > best_score.get(mint, (-1.0, -1.0)):
            best_score[mint] = score
            pool_map[mint] = pair_addr

    async def discover_liquid_pools(self, min_lp: float = 100_000.0) -> dict[str, str]:
        """Dynamically discover active liquid Raydium/Orca/Meteora pools (no hardcoded tickers)."""
        now = time.time()
        if self._pool_cache and (now - self._pool_cache_ts) < self.pool_ttl:
            return dict(self._pool_cache)

        pool_map: dict[str, str] = {}
        best_score: dict[str, tuple[float, float]] = {}

        # 1. Dynamic live trending boosts & profiles from DexScreener
        dyn_mints: list[str] = []
        seen_mints: set[str] = set()
        for url in (
            "https://api.dexscreener.com/token-boosts/top/v1",
            "https://api.dexscreener.com/token-boosts/latest/v1",
            "https://api.dexscreener.com/token-profiles/latest/v1",
        ):
            try:
                r = await self._client.get(url)
                if r.status_code != 200:
                    continue
                for x in (r.json() if isinstance(r.json(), list) else []):
                    if str(x.get("chainId", "")).lower() != "solana":
                        continue
                    addr = str(x.get("tokenAddress") or "").strip()
                    if len(addr) >= 32 and addr not in seen_mints:
                        seen_mints.add(addr)
                        dyn_mints.append(addr)
            except Exception:
                continue

        for i in range(0, min(len(dyn_mints), 90), 30):
            chunk = dyn_mints[i : i + 30]
            try:
                tr = await self._client.get(
                    f"https://api.dexscreener.com/latest/dex/tokens/{','.join(chunk)}"
                )
                if tr.status_code == 200:
                    for p in (tr.json().get("pairs") or []):
                        self._register_pair(p, min_lp, pool_map, best_score)
            except Exception:
                continue

        # 2. Generic category/DEX searches (zero hardcoded specific ticker symbols)
        queries = (
            "raydium", "orca", "meteora", "solana",
            "meme", "cat", "dog", "frog", "ai", "pepe",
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
                    self._register_pair(p, min_lp, pool_map, best_score)
            except Exception:
                continue

        if pool_map:
            ranked_mints = sorted(pool_map.keys(), key=lambda m: best_score.get(m, (0.0, 0.0)), reverse=True)
            self._pool_cache = {m: pool_map[m] for m in ranked_mints[:100]}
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
        # Polite minimum gap between GeckoTerminal calls (~3.3 calls/min max to avoid 429s on shared IPs)
        if (now - self._last_net_fetch_ts) < 18.0:
            return (cached[1] if cached else []), False
        self._last_net_fetch_ts = now
        try:
            r = await self._client.get(
                f"https://api.geckoterminal.com/api/v2/networks/solana/pools/{pair_address}/ohlcv/hour",
                params={"aggregate": 1, "limit": limit},
            )
            if r.status_code == 429:
                self._consecutive_429 += 1
                exp_cooldown = min(1200.0, 180.0 * (2 ** min(self._consecutive_429 - 1, 3)))
                retry_after = r.headers.get("Retry-After")
                try:
                    header_cd = float(retry_after) if retry_after else 0.0
                except ValueError:
                    header_cd = 0.0
                cooldown = max(exp_cooldown, header_cd)
                self._backoff_until = now + cooldown
                self.health["status"] = "degraded"
                self.health["error"] = f"HTTP 429 (backing off {int(cooldown)}s, streak={self._consecutive_429})"
                return (cached[1] if cached else []), True
            if r.status_code != 200:
                self.health["status"] = "degraded"
                self.health["error"] = f"HTTP {r.status_code}"
                return (cached[1] if cached else []), True
            rows = (((r.json().get("data") or {}).get("attributes") or {}).get("ohlcv_list") or [])
            candles = list(reversed(rows))
            if candles:
                self._ohlcv_cache[pair_address] = (now, candles)
                self._save_cache_to_disk()
            self._backoff_until = 0.0
            self._consecutive_429 = 0
            self.health["status"] = "ok"
            self.health["last_ok"] = now
            self.health["error"] = ""
            self.health["items"] = len(self._ohlcv_cache)
            return candles, True
        except Exception as exc:
            self.health["status"] = "degraded"
            self.health["error"] = str(exc)[:120]
            return (cached[1] if cached else []), True
