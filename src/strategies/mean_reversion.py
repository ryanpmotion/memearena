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
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        self.health: dict[str, dict[str, Any]] = {
            "geckoterminal": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
            "mean_reversion_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_geckoterminal_mints(self) -> list[str]:
        mints: list[str] = []
        try:
            for page in (1, 2):
                r = await self._client.get(
                    "https://api.geckoterminal.com/api/v2/networks/solana/trending_pools",
                    params={"page": page},
                )
                if r.status_code != 200:
                    if page == 1:
                        self.health["geckoterminal"]["status"] = "degraded"
                        self.health["geckoterminal"]["error"] = f"HTTP {r.status_code}"
                        return []
                    continue
                data = (r.json().get("data") or [])
                for item in data:
                    rel = ((item.get("relationships") or {}).get("base_token") or {}).get("data") or {}
                    raw_id = str(rel.get("id") or "")
                    if raw_id.startswith("solana_"):
                        m = raw_id.removeprefix("solana_").strip()
                        if len(m) >= 32:
                            mints.append(m)
            self.health["geckoterminal"]["status"] = "ok"
            self.health["geckoterminal"]["last_ok"] = time.time()
            self.health["geckoterminal"]["error"] = ""
            self.health["geckoterminal"]["items"] = len(mints)
        except Exception as exc:
            self.health["geckoterminal"]["status"] = "degraded"
            self.health["geckoterminal"]["error"] = str(exc)[:120]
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

            # Calibrated Dip-Reversal Setup:
            # 1) Healthy 1h pullback (-40% to -4.5%)
            # 2) Stabilizing/bouncing 5m frame (-0.5% to +30%, NOT chasing vertical tops)
            # 3) Buyer absorption (buys_5m >= 6 and B/S >= 1.05)
            is_dip_flush = -40.0 <= chg_1h <= -4.5
            is_stabilizing = -0.5 <= chg_5m <= 30.0
            is_absorbed = mkt.buys_5m >= 6 and bs_5m >= 1.05

            if not scan_res.is_blocked and not (is_dip_flush and is_stabilizing and is_absorbed):
                continue

            # Score based on flush depth sweet-spot (~-16%), buyer absorption, and LP depth
            flush_score = max(0.0, 1.0 - abs(chg_1h + 16.0) / 24.0)
            bounce_score = min(1.0, max(0.0, (chg_5m + 0.5) / 10.0))
            abs_score = min(1.0, max(0.0, (bs_5m - 0.95) / 1.2))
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

        self.health["mean_reversion_scan"]["status"] = "ok"
        self.health["mean_reversion_scan"]["last_ok"] = now
        self.health["mean_reversion_scan"]["items"] = evaluated

        signals.sort(key=lambda s: (s.metadata.get("injection_score", 0) >= 50, s.confidence), reverse=True)
        return signals[:8], injection_alerts
