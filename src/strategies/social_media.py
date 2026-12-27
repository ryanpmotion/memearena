from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any

import httpx

from src.market.live_data import LiveMarketClient, USER_AGENT
from src.models import StrategySignal, TokenMarketData
from src.security.sanitizer import sanitize_many

# Extract Solana base58 addresses (32-44 chars) and $CASHTAGS
_SOL_ADDR_RE = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{32,44}\b")
_CASHTAG_RE = re.compile(r"\$([A-Za-z][A-Za-z0-9_]{1,14})\b")
_IGNORED_CASHTAGS = {
    "SOL", "USDC", "USDT", "BTC", "ETH", "BNB", "USD", "EUR", "GBP",
    "WIF", "BONK", "JUP", "RAY", "PYTH", "ORCA", "WSOL",
}

_POSITIVE_WORDS = {
    "breakout", "volume", "viral", "trending", "community", "organic",
    "listing", "momentum", "strong", "growing", "holders", "bullish",
}
_SHILL_PENALTY_WORDS = {
    "100x", "1000x", "guaranteed", "presale", "airdrop", "dm", "vip",
    "insider", "free money", "rugproof", "send sol", "double your",
}


class SocialMediaStrategy:
    """Strategy 1: Scrapes live online media sources for Solana meme coin momentum.

    Free zero-key live sources:
      1. DexScreener Token Profiles & Boosts (social links + descriptions, heavily sanitized)
      2. Reddit public JSON (r/SolanaMemeCoins, r/CryptoMoonShots, r/solana)
    Optional upgrade (automatically activates when X_BEARER_TOKEN is set in .env):
      3. X (Twitter) API v2 Recent Search
    """

    NAME = "social_media"

    def __init__(self, market: LiveMarketClient, x_bearer_token: str = "") -> None:
        self.market = market
        self.x_bearer_token = x_bearer_token.strip()
        self._client = httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        self.health: dict[str, dict[str, Any]] = {
            "dexscreener_social": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
            "reddit": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
            "x_api": {
                "status": "ok" if self.x_bearer_token else "optional_unconfigured",
                "last_ok": 0.0,
                "error": "" if self.x_bearer_token else "Add X_BEARER_TOKEN in .env to enable direct X search",
                "items": 0,
            },
        }
        self.last_injection_catches: list[dict[str, Any]] = []

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_reddit_posts(self) -> list[dict[str, str]]:
        posts: list[dict[str, str]] = []
        subreddits = ["SolanaMemeCoins", "CryptoMoonShots"]
        ok_any = False
        last_err = ""
        for sub in subreddits:
            try:
                r = await self._client.get(
                    f"https://www.reddit.com/r/{sub}/new.json",
                    params={"limit": 15},
                    headers={"User-Agent": "MemeArenaPaperTrader/1.0 (by /u/localresearch)"},
                )
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}"
                    continue
                ok_any = True
                children = ((r.json().get("data") or {}).get("children") or [])
                for c in children:
                    d = c.get("data") or {}
                    posts.append(
                        {
                            "source": f"reddit:r/{sub}",
                            "text": f"{d.get('title', '')} {d.get('selftext', '')[:400]}",
                            "score": str(int(d.get("score") or 0)),
                        }
                    )
            except Exception as exc:
                last_err = str(exc)[:120]

        self.health["reddit"]["items"] = len(posts)
        if ok_any:
            self.health["reddit"]["status"] = "ok"
            self.health["reddit"]["last_ok"] = time.time()
            self.health["reddit"]["error"] = ""
        else:
            self.health["reddit"]["status"] = "degraded"
            self.health["reddit"]["error"] = last_err or "rate-limited"
        return posts

    async def _fetch_x_recent_posts(self) -> list[dict[str, str]]:
        if not self.x_bearer_token:
            return []
        try:
            r = await self._client.get(
                "https://api.twitter.com/2/tweets/search/recent",
                params={
                    "query": "(solana OR pumpfun OR #solana) (memecoin OR $) -is:retweet lang:en",
                    "max_results": 25,
                    "tweet.fields": "public_metrics,created_at",
                },
                headers={"Authorization": f"Bearer {self.x_bearer_token}"},
            )
            r.raise_for_status()
            data = r.json().get("data") or []
            posts = []
            for t in data:
                metrics = t.get("public_metrics") or {}
                engagement = int(metrics.get("like_count") or 0) + int(metrics.get("retweet_count") or 0) * 2
                posts.append(
                    {
                        "source": "x_api",
                        "text": str(t.get("text") or ""),
                        "score": str(engagement),
                    }
                )
            self.health["x_api"]["status"] = "ok"
            self.health["x_api"]["last_ok"] = time.time()
            self.health["x_api"]["error"] = ""
            self.health["x_api"]["items"] = len(posts)
            return posts
        except Exception as exc:
            self.health["x_api"]["status"] = "degraded"
            self.health["x_api"]["error"] = str(exc)[:140]
            return []

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        """Collect social/media mentions, sanitize untrusted descriptions, resolve live pairs."""
        now = time.time()
        mentions_by_mint: dict[str, list[dict[str, str]]] = {}
        cashtag_counts: Counter[str] = Counter()
        descriptions_by_mint: dict[str, str] = {}
        injection_alerts: list[dict[str, Any]] = []

        # 1. Live DexScreener token profiles & boosts (real-time social links + descriptions)
        profiles = await self.market.fetch_token_profiles("solana")
        boosts_top = await self.market.fetch_token_boosts("solana", top=True)
        boosts_latest = await self.market.fetch_token_boosts("solana", top=False)
        social_items = profiles + boosts_top + boosts_latest

        self.health["dexscreener_social"]["items"] = len(social_items)
        self.health["dexscreener_social"]["status"] = "ok" if social_items else "degraded"
        if social_items:
            self.health["dexscreener_social"]["last_ok"] = now

        for item in social_items[:60]:
            mint = str(item.get("tokenAddress") or "").strip()
            if not mint or len(mint) < 32:
                continue
            desc = str(item.get("description") or "")
            links = item.get("links") or []
            has_x = any("twitter.com" in str(l.get("url", "")).lower() or "x.com" in str(l.get("url", "")).lower() for l in links if isinstance(l, dict))
            has_tg = any("t.me" in str(l.get("url", "")).lower() for l in links if isinstance(l, dict))
            src = "dexscreener_boost" if item in boosts_top or item in boosts_latest else "dexscreener_profile"
            bonus = (" [has_X]" if has_x else "") + (" [has_TG]" if has_tg else "")
            if desc:
                descriptions_by_mint[mint] = desc
            mentions_by_mint.setdefault(mint, []).append(
                {"source": src + bonus, "text": desc, "score": str(item.get("totalAmount") or item.get("amount") or 10)}
            )

        # 2. Reddit & optional X API posts
        reddit_posts = await self._fetch_reddit_posts()
        x_posts = await self._fetch_x_recent_posts()
        external_posts = reddit_posts + x_posts

        for post in external_posts:
            txt = post.get("text", "")
            for addr in _SOL_ADDR_RE.findall(txt):
                if len(addr) >= 32:
                    mentions_by_mint.setdefault(addr, []).append(post)
            for tag in _CASHTAG_RE.findall(txt):
                up = tag.upper()
                if up not in _IGNORED_CASHTAGS and len(up) >= 2:
                    cashtag_counts[up] += 1

        # Resolve top 5 mentioned cashtags via DexScreener search
        cashtag_texts: dict[str, list[str]] = {}
        for tag, count in cashtag_counts.most_common(5):
            if count < 1:
                continue
            pair = await self.market.search_solana_pair(tag)
            if pair and pair.mint:
                cashtag_texts.setdefault(pair.mint, []).append(f"cashtag:${tag} mentions={count}")
                mentions_by_mint.setdefault(pair.mint, []).append(
                    {"source": "social_cashtag", "text": f"${tag} mentioned {count}x", "score": str(count * 10)}
                )

        # Fetch live market data for candidate mints
        candidate_mints = list(mentions_by_mint.keys())[:30]
        market_map = await self.market.fetch_tokens_market_data(candidate_mints)

        signals: list[StrategySignal] = []
        for mint, mkt in market_map.items():
            # Attach profile description so Guardrails ALWAYS scans it too
            if mint in descriptions_by_mint and not mkt.description:
                mkt.description = descriptions_by_mint[mint]

            items = mentions_by_mint.get(mint, [])
            untrusted_texts = [it.get("text", "") for it in items if it.get("text")]
            scan_res = sanitize_many([mkt.name, mkt.symbol, mkt.description, *untrusted_texts])

            # Record injection attempts explicitly for visibility
            if scan_res.is_blocked or scan_res.threat_flags:
                alert = {
                    "timestamp": now,
                    "strategy": self.NAME,
                    "mint": mint,
                    "symbol": mkt.symbol,
                    "score": scan_res.injection_score,
                    "flags": scan_res.threat_flags,
                    "blocked": scan_res.is_blocked,
                    "preview": scan_res.original_preview[:180],
                }
                injection_alerts.append(alert)

            # Deterministic numeric scoring (text sentiment has bounded tiny weight;
            # NO text can ever override risk limits or force a trade!)
            clean_low = scan_res.clean_text.lower()
            pos_hits = sum(1 for w in _POSITIVE_WORDS if w in clean_low)
            shill_hits = sum(1 for w in _SHILL_PENALTY_WORDS if w in clean_low)

            unique_sources = len({it["source"].split()[0] for it in items})
            has_x_social = any(
                str(s.get("type", "")).lower() in ("twitter", "x")
                for s in (mkt.socials or [])
                if isinstance(s, dict)
            ) or any("has_X" in it["source"] for it in items)

            buy_ratio = mkt.buys_5m / max(mkt.sells_5m, 1)
            vol_score = min(1.0, mkt.volume_5m_usd / 25_000.0)
            liq_score = min(1.0, mkt.liquidity_usd / 80_000.0)
            momentum_score = 0.0
            if 2.0 <= mkt.price_change_5m_pct <= 80.0:
                momentum_score = 0.85
            elif -10.0 <= mkt.price_change_5m_pct < 2.0:
                momentum_score = 0.45

            raw_conf = (
                0.24 * vol_score
                + 0.20 * liq_score
                + 0.22 * min(1.0, buy_ratio / 1.8)
                + 0.14 * momentum_score
                + 0.10 * (1.0 if has_x_social else 0.3)
                + 0.05 * min(1.0, unique_sources / 2.0)
                + 0.05 * min(1.0, pos_hits / 3.0)
                - 0.12 * min(1.0, shill_hits / 2.0)
            )
            conf = round(max(0.0, min(1.0, raw_conf)), 3)

            # Still emit blocked injection candidates to the guardrail engine so the
            # dashboard logs the exact shield block cleanly; skip ultra-low noise otherwise.
            if not scan_res.is_blocked and conf < 0.46:
                continue

            src_summary = ", ".join(sorted({it["source"].split()[0] for it in items}))[:80]
            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mint,
                    symbol=mkt.symbol,
                    name=mkt.name,
                    side="BUY",
                    confidence=conf,
                    source=src_summary or "social_media",
                    reason=(
                        f"Social score={conf:.2f} | src={src_summary} | "
                        f"vol5m=${mkt.volume_5m_usd:,.0f} | B/S={mkt.buys_5m}/{mkt.sells_5m}"
                    ),
                    market=mkt,
                    untrusted_texts=untrusted_texts,
                    timestamp=now,
                    metadata={
                        "has_x": has_x_social,
                        "mentions": len(items),
                        "unique_sources": unique_sources,
                        "injection_score": scan_res.injection_score,
                        "injection_flags": scan_res.threat_flags,
                    },
                )
            )

        # Sort highest confidence first (capped per cycle to avoid spam)
        signals.sort(key=lambda s: (s.metadata.get("injection_score", 0) >= 50, s.confidence), reverse=True)
        self.last_injection_catches = injection_alerts[:20]
        return signals[:8], injection_alerts
