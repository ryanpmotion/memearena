from __future__ import annotations

import time
from typing import Any

import httpx

from src.models import RugCheckReport, TokenMarketData

DEXSCREENER_BASE = "https://api.dexscreener.com"
RUGCHECK_BASE = "https://api.rugcheck.xyz/v1"

USER_AGENT = "MemeArenaPaperTrader/1.0 (+local-research)"


class LiveMarketClient:
    """Zero-key real-time Solana market & on-chain safety client."""

    def __init__(self, timeout: float = 12.0) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        self._rug_cache: dict[str, tuple[float, RugCheckReport]] = {}
        self.health: dict[str, dict[str, Any]] = {
            "dexscreener": {"status": "idle", "last_ok": 0.0, "latency_ms": 0, "error": ""},
            "rugcheck": {"status": "idle", "last_ok": 0.0, "latency_ms": 0, "error": ""},
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_sol_regime(self, cache_ttl: float = 120.0) -> dict[str, Any]:
        """Lightweight macro regime filter using live SOL/USDC 1h & 5m change (cached 2m).

        Inspired by crypto regime-trading repos (HMM_TR_Alg, crypto-regime-trader):
          - RISK_ON      (SOL 1h >= -2.5%): full allowed position sizing (1.0x)
          - CHOP_CAUTION (-5.0% <= SOL 1h < -2.5%): half position sizing (0.5x)
          - RISK_OFF     (SOL 1h < -5.0%): pause new BUY entries (0.0x)
        """
        now = time.time()
        cached = getattr(self, "_sol_regime_cache", None)
        if cached and (now - cached[0]) < cache_ttl:
            return cached[1]
        wsol = "So11111111111111111111111111111111111111112"
        data = await self.fetch_tokens_market_data([wsol])
        sol = data.get(wsol)
        if not sol:
            return {"regime": "UNKNOWN", "sol_1h_pct": 0.0, "sol_price_usd": 0.0, "size_mult": 1.0}
        chg1h = sol.price_change_1h_pct
        if chg1h < -5.0:
            regime, mult = "RISK_OFF", 0.0
        elif chg1h < -2.5:
            regime, mult = "CHOP_CAUTION", 0.5
        else:
            regime, mult = "RISK_ON", 1.0
        res = {
            "regime": regime,
            "sol_1h_pct": round(chg1h, 2),
            "sol_5m_pct": round(sol.price_change_5m_pct, 2),
            "sol_price_usd": round(sol.price_usd, 2),
            "size_mult": mult,
        }
        self._sol_regime_cache = (now, res)
        return res

    def _record_health(self, name: str, ok: bool, latency_ms: int, error: str = "") -> None:
        entry = self.health.setdefault(
            name, {"status": "idle", "last_ok": 0.0, "latency_ms": 0, "error": ""}
        )
        entry["latency_ms"] = latency_ms
        if ok:
            entry["status"] = "ok"
            entry["last_ok"] = time.time()
            entry["error"] = ""
        else:
            entry["status"] = "degraded"
            entry["error"] = error[:160]

    async def fetch_token_profiles(self, chain: str = "solana") -> list[dict[str, Any]]:
        t0 = time.monotonic()
        try:
            r = await self._client.get(f"{DEXSCREENER_BASE}/token-profiles/latest/v1")
            r.raise_for_status()
            data = r.json()
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", True, ms)
            if not isinstance(data, list):
                return []
            return [d for d in data if str(d.get("chainId", "")).lower() == chain]
        except Exception as exc:
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", False, ms, str(exc))
            return []

    async def fetch_token_boosts(self, chain: str = "solana", top: bool = True) -> list[dict[str, Any]]:
        endpoint = "token-boosts/top/v1" if top else "token-boosts/latest/v1"
        t0 = time.monotonic()
        try:
            r = await self._client.get(f"{DEXSCREENER_BASE}/{endpoint}")
            r.raise_for_status()
            data = r.json()
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", True, ms)
            if not isinstance(data, list):
                return []
            return [d for d in data if str(d.get("chainId", "")).lower() == chain]
        except Exception as exc:
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", False, ms, str(exc))
            return []

    @staticmethod
    def _pair_rank(
        m: TokenMarketData,
        preferred_pair: str = "",
        is_std_quote: bool = True,
    ) -> tuple[int, int, int, int, int, float, float]:
        """Rank Solana pools: prefer exact open-position pool, standard SOL/USDC quote, active >=$50k LP."""
        is_preferred = (
            1
            if (preferred_pair and m.pair_address and m.pair_address.lower() == preferred_pair.lower())
            else 0
        )
        has_price = 1 if m.price_usd > 0 else 0
        std_quote = 1 if is_std_quote else 0
        has_viable_liq = 1 if m.liquidity_usd >= 50_000.0 else 0
        has_5m_activity = (
            1 if (has_viable_liq and m.volume_5m_usd > 0.0 and (m.buys_5m + m.sells_5m) > 0) else 0
        )
        activity_score = (m.volume_1h_usd + m.volume_5m_usd * 6.0) if has_viable_liq else 0.0
        return (
            is_preferred,
            has_price,
            std_quote,
            has_viable_liq,
            has_5m_activity,
            activity_score,
            m.liquidity_usd,
        )

    async def fetch_tokens_market_data(
        self,
        mints: list[str],
        preferred_pairs: dict[str, str] | None = None,
    ) -> dict[str, TokenMarketData]:
        """Fetch live Solana pairs from DexScreener without 30-pair multi-mint truncation."""
        unique = [m.strip() for m in dict.fromkeys(mints) if m and len(m.strip()) >= 32]
        result: dict[str, TokenMarketData] = {}
        if not unique:
            return result

        pref = preferred_pairs or {}
        best_ranks: dict[str, tuple[int, int, int, int, int, float, float]] = {}
        # Query individually when tracking open positions so DexScreener's 30-pair cap never hides our pool
        chunk_size = 1 if pref else 10
        std_quotes = {"SOL", "WSOL", "USDC", "USDT"}

        for i in range(0, len(unique), chunk_size):
            chunk = unique[i : i + chunk_size]
            t0 = time.monotonic()
            try:
                r = await self._client.get(
                    f"{DEXSCREENER_BASE}/latest/dex/tokens/{','.join(chunk)}"
                )
                r.raise_for_status()
                payload = r.json()
                ms = int((time.monotonic() - t0) * 1000)
                self._record_health("dexscreener", True, ms)
                pairs = payload.get("pairs") or []
                for p in pairs:
                    if str(p.get("chainId", "")).lower() != "solana":
                        continue
                    parsed = self._parse_pair(p)
                    if not parsed:
                        continue
                    quote_sym = str((p.get("quoteToken") or {}).get("symbol") or "").upper()
                    is_std_quote = quote_sym in std_quotes
                    pref_pair = pref.get(parsed.mint, "")
                    cand_rank = self._pair_rank(parsed, pref_pair, is_std_quote=is_std_quote)
                    prev_rank = best_ranks.get(parsed.mint)
                    if prev_rank is None or cand_rank > prev_rank:
                        best_ranks[parsed.mint] = cand_rank
                        result[parsed.mint] = parsed
            except Exception as exc:
                ms = int((time.monotonic() - t0) * 1000)
                self._record_health("dexscreener", False, ms, str(exc))

        return result

    async def search_solana_pair(self, query: str) -> TokenMarketData | None:
        q = query.strip().lstrip("$")
        if len(q) < 2 or len(q) > 48:
            return None
        t0 = time.monotonic()
        try:
            r = await self._client.get(f"{DEXSCREENER_BASE}/latest/dex/search", params={"q": q})
            r.raise_for_status()
            payload = r.json()
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", True, ms)
            pairs = [
                p
                for p in (payload.get("pairs") or [])
                if str(p.get("chainId", "")).lower() == "solana"
            ]
            if not pairs:
                return None
            # Prefer exact symbol match with highest liquidity
            q_low = q.lower()
            exact = [
                p for p in pairs if str((p.get("baseToken") or {}).get("symbol", "")).lower() == q_low
            ]
            candidates = exact if exact else pairs
            candidates.sort(key=lambda p: float((p.get("liquidity") or {}).get("usd") or 0.0), reverse=True)
            return self._parse_pair(candidates[0])
        except Exception as exc:
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("dexscreener", False, ms, str(exc))
            return None

    async def fetch_rugcheck(self, mint: str, cache_ttl: float = 300.0) -> RugCheckReport:
        now = time.time()
        cached = self._rug_cache.get(mint)
        if cached and (now - cached[0]) < cache_ttl:
            return cached[1]

        t0 = time.monotonic()
        try:
            r = await self._client.get(f"{RUGCHECK_BASE}/tokens/{mint}/report")
            if r.status_code != 200:
                # Try lighter summary endpoint
                r = await self._client.get(f"{RUGCHECK_BASE}/tokens/{mint}/report/summary")
            r.raise_for_status()
            data = r.json()
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("rugcheck", True, ms)

            raw_score = int(data.get("score_normalised") if data.get("score_normalised") is not None else data.get("score") or 0)
            # RugCheck's raw `score` can be 0..10000+, while `score_normalised` is ~0..100.
            # Scale normalized score * 30 only if raw `score` is absent.
            if data.get("score") is not None:
                score = int(data.get("score") or 0)
            else:
                score = raw_score * 50

            risks_raw = data.get("risks") or []
            risk_names = [str(rk.get("name", "")) for rk in risks_raw if isinstance(rk, dict)]

            # Determine mint/freeze authority status
            token_info = data.get("token") or {}
            mint_auth = token_info.get("mintAuthority")
            freeze_auth = token_info.get("freezeAuthority")
            if mint_auth is None and "mintAuthority" in data:
                mint_auth = data.get("mintAuthority")
            if freeze_auth is None and "freezeAuthority" in data:
                freeze_auth = data.get("freezeAuthority")

            mint_active = bool(mint_auth) or any(
                "mint authority" in n.lower() and "enabled" in n.lower() for n in risk_names
            )
            freeze_active = bool(freeze_auth) or any(
                "freeze authority" in n.lower() and "enabled" in n.lower() for n in risk_names
            )

            top_holders = data.get("topHolders") or []
            top10_pct = 0.0
            single_pct = 0.0
            if isinstance(top_holders, list) and top_holders:
                non_insider_pcts: list[float] = []
                for h in top_holders[:15]:
                    if not isinstance(h, dict):
                        continue
                    pct = float(h.get("pct") or 0.0)
                    # RugCheck topHolders sometimes uses 0..100 or 0..1
                    if 0 < pct <= 1.0 and sum(float(x.get("pct") or 0.0) for x in top_holders[:5]) <= 1.5:
                        pct *= 100.0
                    non_insider_pcts.append(pct)
                non_insider_pcts.sort(reverse=True)
                if non_insider_pcts:
                    single_pct = non_insider_pcts[0]
                    top10_pct = sum(non_insider_pcts[:10])
            else:
                # Summary endpoint doesn't always include topHolders; infer conservatively
                top10_pct = 0.0
                single_pct = 0.0

            risk_level = "GOOD" if score <= 1000 else ("WARN" if score <= 3500 else "DANGER")
            report = RugCheckReport(
                mint=mint,
                available=True,
                score=score,
                risk_level=risk_level,
                mint_authority_active=mint_active,
                freeze_authority_active=freeze_active,
                top10_holders_pct=round(top10_pct, 2),
                single_holder_pct=round(single_pct, 2),
                lp_locked_pct=round(float(data.get("totalLPProviders") or 0.0), 2),
                risks=risk_names[:8],
            )
            self._rug_cache[mint] = (now, report)
            return report
        except Exception as exc:
            ms = int((time.monotonic() - t0) * 1000)
            self._record_health("rugcheck", False, ms, str(exc))
            return RugCheckReport(
                mint=mint,
                available=False,
                error=str(exc)[:140],
                risk_level="UNAVAILABLE",
            )

    @staticmethod
    def _parse_pair(p: dict[str, Any]) -> TokenMarketData | None:
        base = p.get("baseToken") or {}
        mint = str(base.get("address") or "").strip()
        if not mint:
            return None
        created_ms = p.get("pairCreatedAt")
        age_min = 0.0
        if created_ms:
            try:
                age_min = max(0.0, (time.time() * 1000.0 - float(created_ms)) / 60_000.0)
            except Exception:
                age_min = 0.0

        txns = p.get("txns") or {}
        m5 = txns.get("m5") or {}
        h1 = txns.get("h1") or {}
        vol = p.get("volume") or {}
        chg = p.get("priceChange") or {}
        info = p.get("info") or {}

        return TokenMarketData(
            mint=mint,
            symbol=str(base.get("symbol") or "UNKNOWN")[:24],
            name=str(base.get("name") or "Unknown Token")[:80],
            pair_address=str(p.get("pairAddress") or ""),
            dex_id=str(p.get("dexId") or ""),
            price_usd=float(p.get("priceUsd") or 0.0),
            liquidity_usd=float((p.get("liquidity") or {}).get("usd") or 0.0),
            market_cap_usd=float(p.get("marketCap") or p.get("fdv") or 0.0),
            volume_5m_usd=float(vol.get("m5") or 0.0),
            volume_1h_usd=float(vol.get("h1") or 0.0),
            volume_24h_usd=float(vol.get("h24") or 0.0),
            buys_5m=int(m5.get("buys") or 0),
            sells_5m=int(m5.get("sells") or 0),
            buys_1h=int(h1.get("buys") or 0),
            sells_1h=int(h1.get("sells") or 0),
            price_change_5m_pct=float(chg.get("m5") or 0.0),
            price_change_1h_pct=float(chg.get("h1") or 0.0),
            pair_age_minutes=age_min,
            socials=info.get("socials") or [],
            urls=[w.get("url", "") for w in (info.get("websites") or []) if isinstance(w, dict)],
            url=str(p.get("url") or f"https://dexscreener.com/solana/{mint}"),
        )
