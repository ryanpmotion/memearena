from __future__ import annotations

import time
from typing import Any

import httpx

from src.market.live_data import LiveMarketClient, USER_AGENT
from src.models import StrategySignal, TokenMarketData
from src.security.sanitizer import sanitize_many


class MeanReversionStrategy:
    """Strategy 2 (replaces Social Media Scraper): Post-Flush Dip-Reversal / Mean Reversion.

    Designed to be genuinely UNCORRELATED with Smart-Money & hype chasing:
      - Discovers established, liquid Solana pools via GeckoTerminal trending pools
        + DexScreener broader search (distinct from DexScreener boosts/profiles).
      - Never chases green parabolic tops.
      - Waits for a healthy established meme coin to flush (-7% to -38% over 1h),
        stabilize on the 5m frame (+0.5% to +30%), and show buyer absorption
        (buys_5m / sells_5m >= 1.15).
    """

    NAME = "mean_reversion"

    def __init__(self, market: LiveMarketClient) -> None:
        self.market = market
        self._client = httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json;version=20230203"},
            follow_redirects=True,
        )
        self.health: dict[str, dict[str, Any]] = {
            "geckoterminal": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
            "mean_reversion_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }
        # 2-cycle persistence tracker: mint -> (last_ts, last_price, streak)
        self._confirm_state: dict[str, tuple[float, float, int]] = {}
        # Cache GeckoTerminal trending pools for 3 minutes + backoff on 429 rate limits
        self._gt_cache_ts: float = 0.0
        self._gt_cache_mints: list[str] = []
        self._gt_backoff_until: float = 0.0
        self._gt_429_streak: int = 0

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_geckoterminal_mints(self, cache_ttl: float = 180.0) -> list[str]:
        now = time.time()
        if self._gt_cache_mints and (now - self._gt_cache_ts) < cache_ttl:
            return list(self._gt_cache_mints)
        if now < self._gt_backoff_until:
            return list(self._gt_cache_mints)
        mints: list[str] = []
        try:
            r = await self._client.get(
                "https://api.geckoterminal.com/api/v2/networks/solana/trending_pools",
                params={"page": 1},
            )
            if r.status_code == 429:
                self._gt_429_streak += 1
                retry_after = r.headers.get("Retry-After")
                try:
                    cooldown = max(120.0, float(retry_after)) if retry_after else 0.0
                except ValueError:
                    cooldown = 0.0
                if cooldown <= 0.0:
                    cooldown = min(900.0, 180.0 * (2 ** min(self._gt_429_streak - 1, 2)))
                self._gt_backoff_until = now + cooldown
                self.health["geckoterminal"]["status"] = "degraded"
                self.health["geckoterminal"]["error"] = f"HTTP 429 (backing off {int(cooldown)}s)"
                return list(self._gt_cache_mints)
            if r.status_code != 200:
                self.health["geckoterminal"]["status"] = "degraded"
                self.health["geckoterminal"]["error"] = f"HTTP {r.status_code}"
                return list(self._gt_cache_mints)
            data = (r.json().get("data") or [])
            for item in data:
                rel = ((item.get("relationships") or {}).get("base_token") or {}).get("data") or {}
                raw_id = str(rel.get("id") or "")
                if raw_id.startswith("solana_"):
                    m = raw_id.removeprefix("solana_").strip()
                    if len(m) >= 32:
                        mints.append(m)
            if mints:
                self._gt_cache_mints = mints
                self._gt_cache_ts = now
            self._gt_429_streak = 0
            self._gt_backoff_until = 0.0
            self.health["geckoterminal"]["status"] = "ok"
            self.health["geckoterminal"]["last_ok"] = now
            self.health["geckoterminal"]["error"] = ""
            self.health["geckoterminal"]["items"] = len(mints)
        except Exception as exc:
            self.health["geckoterminal"]["status"] = "degraded"
            self.health["geckoterminal"]["error"] = str(exc)[:120]
            return list(self._gt_cache_mints)
        return mints

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        now = time.time()
        gt_mints = await self._fetch_geckoterminal_mints()

        # Also pull liquid Solana pairs from DexScreener search (aligned to >= $50k LP)
        search_mints: list[str] = []
        for q in ("SOL", "raydium", "orca", "meteora", "meme"):
            try:
                r = await self._client.get(
                    "https://api.dexscreener.com/latest/dex/search",
                    params={"q": q},
                )
                if r.status_code == 200:
                    for p in (r.json().get("pairs") or []):
                        if str(p.get("chainId", "")).lower() != "solana":
                            continue
                        liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
                        if liq < 50_000:
                            continue
                        addr = str((p.get("baseToken") or {}).get("address") or "").strip()
                        if len(addr) >= 32:
                            search_mints.append(addr)
            except Exception:
                continue

        all_mints = list(dict.fromkeys(gt_mints + search_mints))[:65]
        market_map = await self.market.fetch_tokens_market_data(all_mints)

        signals: list[StrategySignal] = []
        injection_alerts: list[dict[str, Any]] = []
        evaluated = 0

        for mint, mkt in market_map.items():
            evaluated += 1
            # Scan untrusted metadata even though this strategy is purely quantitative
            scan_res = sanitize_many([mkt.name, mkt.symbol, mkt.description])
            if scan_res.is_blocked or scan_res.threat_flags:
                injection_alerts.append(
                    {
                        "timestamp": now,
                        "strategy": self.NAME,
                        "mint": mint,
                        "symbol": mkt.symbol,
                        "score": scan_res.injection_score,
                        "flags": scan_res.threat_flags,
                        "blocked": scan_res.is_blocked,
                        "preview": scan_res.original_preview[:180],
                    }
                )

            # Skip brand-new launch noise, thin pools & high-fee PumpSwap/Moonshot churn
            if mkt.pair_age_minutes < 25.0 or mkt.liquidity_usd < 50_000.0:
                continue
            dex_lower = (mkt.dex_id or "").lower()
            if "pump" in dex_lower or "moonshot" in dex_lower:
                continue
            if mkt.volume_5m_usd < 2_500.0 or mkt.volume_1h_usd < 12_000.0:
                continue

            chg_1h = mkt.price_change_1h_pct
            chg_5m = mkt.price_change_5m_pct
            bs_5m = mkt.buys_5m / max(mkt.sells_5m, 1)

            # Calibrated Dip-Reversal Setup (anti-spike + anti-wash-ratio):
            # 1) Healthy 1h pullback (-40% to -4.5%)
            # 2) Calm base-building 5m frame (-0.5% to +6.0%, NOT chasing +9.6% dead-cat spikes like Hedwig)
            # 3) Realistic buyer absorption (buys_5m >= 6 and 1.05 <= B/S <= 6.0, blocks spoofed B/S=27 spikes)
            is_dip_flush = -40.0 <= chg_1h <= -4.5
            is_stabilizing = -0.5 <= chg_5m <= 6.0
            is_absorbed = mkt.buys_5m >= 6 and 1.05 <= bs_5m <= 6.0

            if not scan_res.is_blocked and not (is_dip_flush and is_stabilizing and is_absorbed):
                self._confirm_state.pop(mint, None)
                continue

            # 2-cycle persistence gate: avoid buying 1-candle fakeouts on a single 35s snapshot
            if not scan_res.is_blocked:
                prev_state = self._confirm_state.get(mint)
                if prev_state is not None:
                    prev_ts, prev_price, streak = prev_state
                    gap = now - prev_ts
                    holding = prev_price <= 0 or mkt.price_usd >= prev_price * 0.98
                    if 0.0 <= gap <= 240.0 and holding:
                        new_streak = streak + 1
                    else:
                        new_streak = 1
                else:
                    new_streak = 1
                self._confirm_state[mint] = (now, mkt.price_usd, new_streak)
                if new_streak < 2:
                    continue

            # Score based on flush depth sweet-spot (~-16%), calm base, realistic B/S, and LP depth
            flush_score = max(0.0, 1.0 - abs(chg_1h + 16.0) / 24.0)
            bounce_score = min(1.0, max(0.0, (chg_5m + 0.5) / 6.5))
            abs_score = min(1.0, max(0.0, (min(bs_5m, 4.0) - 0.95) / 1.5))
            liq_score = min(1.0, mkt.liquidity_usd / 150_000.0)

            conf = round(
                max(
                    0.0,
                    min(
                        0.95,
                        0.30 * flush_score + 0.25 * bounce_score + 0.25 * abs_score + 0.20 * liq_score,
                    ),
                ),
                3,
            )
            # Softly scale confidence down on thinner $50k-$100k pools (higher SL gap risk)
            if mkt.liquidity_usd < 100_000.0:
                conf = round(conf * 0.88, 3)

            if not scan_res.is_blocked and conf < 0.40:
                continue

            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mint,
                    symbol=mkt.symbol,
                    name=mkt.name,
                    side="BUY",
                    confidence=conf,
                    source="geckoterminal_mean_rev",
                    reason=(
                        f"Dip reversal | 1h={chg_1h:+.1f}% -> 5m={chg_5m:+.1f}% | "
                        f"B/S={bs_5m:.2f} | LP=${mkt.liquidity_usd:,.0f}"
                    ),
                    market=mkt,
                    timestamp=now,
                    metadata={
                        "chg_1h": chg_1h,
                        "chg_5m": chg_5m,
                        "bs_5m": round(bs_5m, 2),
                        "injection_score": scan_res.injection_score,
                    },
                )
            )

        # Prune stale confirmation entries older than 10 minutes
        self._confirm_state = {m: st for m, st in self._confirm_state.items() if (now - st[0]) <= 600.0}

        self.health["mean_reversion_scan"]["status"] = "ok"
        self.health["mean_reversion_scan"]["last_ok"] = now
        self.health["mean_reversion_scan"]["items"] = evaluated

        signals.sort(key=lambda s: (s.metadata.get("injection_score", 0) >= 50, s.confidence), reverse=True)
        return signals[:8], injection_alerts
