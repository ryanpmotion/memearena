from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.market.live_data import LiveMarketClient, USER_AGENT
from src.models import StrategySignal, TokenMarketData

PUBLIC_SOLANA_RPC_URL = "https://api.mainnet-beta.solana.com"


def _redact_secrets(text: str) -> str:
    """Strip API keys/tokens from URLs or exception messages before exposing in /api/state."""
    return re.sub(r"(api[-_]?key=)[^&\s'\"]+", r"\1***", text, flags=re.IGNORECASE)

WSOL_MINT = "So11111111111111111111111111111111111111112"
STABLE_MINTS = {
    WSOL_MINT,
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
}


class SmartMoneyStrategy:
    """Strategy 2: Tracks real Solana smart-money wallets in real time.

    Supports two live modes:
      - Helius Enhanced Transactions API (when HELIUS_API_KEY is set in .env)
      - Free Public Solana RPC balance-diff swap decoder (zero-key default)

    Also monitors live DEX flow acceleration (smart accumulation signature) as a
    secondary signal when wallets are quiet or public RPC rate-limits briefly.
    """

    NAME = "smart_money"

    def __init__(
        self,
        market: LiveMarketClient,
        wallets_path: Path,
        solana_rpc_url: str = "https://api.mainnet-beta.solana.com",
        helius_api_key: str = "",
    ) -> None:
        self.market = market
        self.wallets_path = wallets_path
        self.solana_rpc_url = solana_rpc_url
        self.helius_api_key = helius_api_key.strip()
        self._client = httpx.AsyncClient(
            timeout=12.0,
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
        )
        self._seen_signatures: set[str] = set()
        self._last_sig_by_wallet: dict[str, str] = {}
        self._recent_buys_2h: dict[str, dict[str, tuple[str, float]]] = {}
        self._wm_history: dict[tuple[str, str], list[tuple[str, float]]] = {}
        self._wallet_flipped_mints: dict[str, set[str]] = {}
        self._muted_wallets: set[str] = set()
        self._last_wallet_poll_ts: float = 0.0
        self._helius_backoff_until: float = 0.0
        self._helius_consecutive_429: int = 0
        self.wallet_poll_interval_seconds: float = 180.0  # 3m throttle saves ~80% Helius credits
        self.recent_wallet_events: list[dict[str, Any]] = []
        self.health: dict[str, dict[str, Any]] = {
            "solana_rpc": {"status": "idle", "last_ok": 0.0, "error": "", "mode": "public_rpc"},
            "helius": {
                "status": "ok" if self.helius_api_key else "optional_unconfigured",
                "last_ok": 0.0,
                "error": "" if self.helius_api_key else "Add HELIUS_API_KEY in .env for instant decoded swaps",
            },
        }

    async def close(self) -> None:
        await self._client.aclose()

    def load_wallets(self) -> list[dict[str, Any]]:
        if not self.wallets_path.exists():
            return []
        try:
            data = json.loads(self.wallets_path.read_text(encoding="utf-8"))
            return [w for w in (data.get("wallets") or []) if isinstance(w, dict) and w.get("address")]
        except Exception:
            return []

    def save_wallets(self, wallets: list[dict[str, Any]]) -> None:
        payload = {
            "description": "Curated Solana smart-money & high-conviction wallets tracked in real time.",
            "wallets": wallets,
        }
        self.wallets_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    async def _has_new_signature(self, address: str) -> bool:
        """1-credit RPC pre-check before burning 100 credits on Helius Enhanced TX."""
        rpc_url = (
            f"https://mainnet.helius-rpc.com/?api-key={self.helius_api_key}"
            if self.helius_api_key
            else self.solana_rpc_url
        )
        try:
            r = await self._client.post(
                rpc_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getSignaturesForAddress",
                    "params": [address, {"limit": 1}],
                },
            )
            if r.status_code == 429:
                return False
            if r.status_code != 200:
                return True  # fail-open to normal poll path
            res = (r.json() or {}).get("result") or []
            if not res:
                return False
            latest_sig = str(res[0].get("signature") or "")
            if not latest_sig:
                return False
            if self._last_sig_by_wallet.get(address) == latest_sig:
                return False
            self._last_sig_by_wallet[address] = latest_sig
            return True
        except Exception:
            return True

    async def _poll_wallet_helius(self, address: str, label: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        now = time.time()
        if now < self._helius_backoff_until:
            return events
        try:
            url = f"https://api.helius.xyz/v0/addresses/{address}/transactions"
            r = await self._client.get(
                url,
                params={"api-key": self.helius_api_key, "limit": 8},
            )
            if r.status_code == 429:
                self._helius_consecutive_429 += 1
                cooldown = min(3600.0, 300.0 * (2 ** min(self._helius_consecutive_429 - 1, 3)))
                self._helius_backoff_until = now + cooldown
                self.health["helius"]["status"] = "degraded"
                self.health["helius"]["error"] = (
                    f"HTTP 429 rate-limited (backing off {int(cooldown)}s, streak={self._helius_consecutive_429})"
                )
                return events
            r.raise_for_status()
            txs = r.json() or []
            self._helius_backoff_until = 0.0
            self._helius_consecutive_429 = 0
            self.health["helius"]["status"] = "ok"
            self.health["helius"]["last_ok"] = now
            self.health["helius"]["error"] = ""
            for tx in txs:
                sig = str(tx.get("signature") or "")
                if not sig or sig in self._seen_signatures:
                    continue
                self._seen_signatures.add(sig)
                transfers = tx.get("tokenTransfers") or []
                for tr in transfers:
                    mint = str(tr.get("mint") or "")
                    if not mint or mint in STABLE_MINTS:
                        continue
                    to_acc = str(tr.get("toUserAccount") or "")
                    from_acc = str(tr.get("fromUserAccount") or "")
                    if to_acc == address:
                        events.append(
                            {
                                "wallet": address,
                                "label": label,
                                "mint": mint,
                                "side": "BUY",
                                "amount": float(tr.get("tokenAmount") or 0.0),
                                "signature": sig,
                                "source": "helius_swap",
                                "timestamp": float(tx.get("timestamp") or time.time()),
                            }
                        )
                    elif from_acc == address:
                        events.append(
                            {
                                "wallet": address,
                                "label": label,
                                "mint": mint,
                                "side": "SELL",
                                "amount": float(tr.get("tokenAmount") or 0.0),
                                "signature": sig,
                                "source": "helius_swap",
                                "timestamp": float(tx.get("timestamp") or time.time()),
                            }
                        )
        except Exception as exc:
            self.health["helius"]["status"] = "degraded"
            self.health["helius"]["error"] = _redact_secrets(str(exc))[:140]
        return events

    async def _poll_wallet_public_rpc(
        self, address: str, label: str, *, force_public: bool = False
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        rpc_url = self.solana_rpc_url
        if force_public and "helius" in rpc_url.lower():
            rpc_url = PUBLIC_SOLANA_RPC_URL
        self.health["solana_rpc"]["mode"] = "public_rpc_fallback" if force_public else "public_rpc"
        try:
            r = await self._client.post(
                rpc_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getSignaturesForAddress",
                    "params": [address, {"limit": 5}],
                },
            )
            r.raise_for_status()
            payload = r.json()
            if payload.get("error"):
                raise RuntimeError(str(payload["error"]))
            sigs = payload.get("result") or []
            self.health["solana_rpc"]["status"] = "ok"
            self.health["solana_rpc"]["last_ok"] = time.time()
            self.health["solana_rpc"]["error"] = ""

            for item in sigs[:3]:
                sig = str(item.get("signature") or "")
                if not sig or item.get("err") is not None or sig in self._seen_signatures:
                    continue
                self._seen_signatures.add(sig)

                tx_res = await self._client.post(
                    rpc_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "getTransaction",
                        "params": [
                            sig,
                            {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0},
                        ],
                    },
                )
                if tx_res.status_code != 200:
                    continue
                tx_data = (tx_res.json().get("result") or {})
                meta = tx_data.get("meta") or {}
                pre_bal = {
                    (b.get("owner"), b.get("mint")): float(
                        ((b.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    )
                    for b in (meta.get("preTokenBalances") or [])
                }
                post_bal = {
                    (b.get("owner"), b.get("mint")): float(
                        ((b.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    )
                    for b in (meta.get("postTokenBalances") or [])
                }
                all_keys = set(pre_bal.keys()) | set(post_bal.keys())
                for owner, mint in all_keys:
                    if owner != address or not mint or mint in STABLE_MINTS:
                        continue
                    delta = post_bal.get((owner, mint), 0.0) - pre_bal.get((owner, mint), 0.0)
                    if abs(delta) <= 0.0:
                        continue
                    events.append(
                        {
                            "wallet": address,
                            "label": label,
                            "mint": mint,
                            "side": "BUY" if delta > 0 else "SELL",
                            "amount": round(abs(delta), 4),
                            "signature": sig,
                            "source": "solana_public_rpc",
                            "timestamp": float(tx_data.get("blockTime") or time.time()),
                        }
                    )
        except Exception as exc:
            self.health["solana_rpc"]["status"] = "degraded"
            self.health["solana_rpc"]["error"] = _redact_secrets(str(exc))[:140]
        return events

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        """Poll tracked smart-money wallets + on-chain DEX accumulation flow."""
        now = time.time()
        wallets = [w for w in self.load_wallets() if w.get("enabled", True)]
        wallet_events: list[dict[str, Any]] = []

        # Poll enabled wallets every 3m (saves ~80% Helius credits; skip auto-muted flip-bots).
        # If Helius hits sustained 429s (streak >= 2), auto-fallback to free public Solana RPC
        # so wallet tracking never goes blind during quota exhaustion.
        should_poll_wallets = (
            self._last_wallet_poll_ts == 0.0
            or (now - self._last_wallet_poll_ts) >= self.wallet_poll_interval_seconds
        )
        if should_poll_wallets:
            self._last_wallet_poll_ts = now
            use_helius = bool(self.helius_api_key) and (now >= self._helius_backoff_until)
            use_rpc_fallback = bool(self.helius_api_key) and (not use_helius) and (self._helius_consecutive_429 >= 2)
            for w in wallets[:8]:
                addr = str(w["address"]).strip()
                if addr in self._muted_wallets:
                    continue
                label = str(w.get("label") or addr[:6])
                if use_helius:
                    # Save ~90% of Helius Enhanced TX credits: only decode if 1-credit RPC sees a new signature
                    if not await self._has_new_signature(addr):
                        continue
                    evts = await self._poll_wallet_helius(addr, label)
                    if time.time() < self._helius_backoff_until:
                        use_helius = False
                        use_rpc_fallback = self._helius_consecutive_429 >= 2
                elif (not self.helius_api_key) or use_rpc_fallback:
                    evts = await self._poll_wallet_public_rpc(addr, label, force_public=use_rpc_fallback)
                else:
                    break
                wallet_events.extend(evts)

        if wallet_events:
            self.recent_wallet_events = (wallet_events + self.recent_wallet_events)[:40]

        # Filter out arb/flip bots across a 10-minute rolling window (not just one batch):
        # if the SAME wallet both BOUGHT and SOLD the exact same mint within 600s,
        # ignore both events as noise instead of copy-buying or panic-selling behind a bot.
        flip_window_sec = 600.0
        for ev in wallet_events:
            key = (ev["wallet"], ev["mint"])
            ev_ts = float(ev.get("timestamp") or now)
            hist = self._wm_history.setdefault(key, [])
            hist.append((ev["side"], ev_ts))

        # Prune stale history entries
        cutoff = now - flip_window_sec
        arb_pairs: set[tuple[str, str]] = set()
        for key in list(self._wm_history.keys()):
            recent = [(s, t) for s, t in self._wm_history[key] if t >= cutoff]
            if not recent:
                del self._wm_history[key]
                continue
            self._wm_history[key] = recent[-20:]
            sides = {s for s, _ in recent}
            if "BUY" in sides and "SELL" in sides:
                arb_pairs.add(key)

        if arb_pairs:
            for w_addr, m_addr in arb_pairs:
                flipped = self._wallet_flipped_mints.setdefault(w_addr, set())
                flipped.add(m_addr)
                if len(flipped) >= 2:
                    self._muted_wallets.add(w_addr)
            wallet_events = [
                ev
                for ev in wallet_events
                if (ev["wallet"], ev["mint"]) not in arb_pairs and ev["wallet"] not in self._muted_wallets
            ]

        # Track convergence across a 2-hour rolling window (not just a single 3m batch!)
        conv_window_sec = 7200.0
        conv_cutoff = now - conv_window_sec
        buys_by_mint: dict[str, list[dict[str, Any]]] = {}
        sells_by_mint: dict[str, list[dict[str, Any]]] = {}
        for ev in wallet_events:
            if ev["side"] == "BUY":
                buys_by_mint.setdefault(ev["mint"], []).append(ev)
                self._recent_buys_2h.setdefault(ev["mint"], {})[ev["wallet"]] = (ev["label"], float(ev.get("timestamp") or now))
            else:
                sells_by_mint.setdefault(ev["mint"], []).append(ev)
        # Prune stale 2h convergence entries
        for m_key in list(self._recent_buys_2h.keys()):
            fresh = {w: v for w, v in self._recent_buys_2h[m_key].items() if v[1] >= conv_cutoff}
            if fresh:
                self._recent_buys_2h[m_key] = fresh
            else:
                del self._recent_buys_2h[m_key]

        # Also pull active DexScreener Solana boosted/profiled pools to score on-chain
        # accumulation behavior (distinct high buy/sell ratio + sustained 1h/5m volume)
        boosts = await self.market.fetch_token_boosts("solana", top=True)
        profiles = await self.market.fetch_token_profiles("solana")
        flow_mints = [
            str(x.get("tokenAddress") or "").strip()
            for x in (boosts + profiles)
            if x.get("tokenAddress")
        ]
        # Store descriptions so guardrail injection shield scans them too!
        desc_map = {
            str(x.get("tokenAddress") or "").strip(): str(x.get("description") or "")
            for x in (boosts + profiles)
            if x.get("tokenAddress") and x.get("description")
        }

        all_candidate_mints = list(dict.fromkeys(list(buys_by_mint.keys()) + list(sells_by_mint.keys()) + flow_mints))[:30]
        market_map = await self.market.fetch_tokens_market_data(all_candidate_mints)

        signals: list[StrategySignal] = []

        # 1. Direct smart-wallet BUY signals (highest priority)
        for mint, evts in buys_by_mint.items():
            mkt = market_map.get(mint)
            if not mkt:
                continue
            # Filter out dust / LP-reward drip transfers (< $25 USD notional when price is known)
            if mkt.price_usd > 0:
                total_usd = sum(float(e.get("amount") or 0.0) for e in evts) * mkt.price_usd
                if total_usd < 25.0:
                    continue
            # Anti-chase / exit-liquidity guard: don't copy-buy into an already-pumped candle
            if mkt.price_change_1h_pct > 15.0 or mkt.price_change_5m_pct > 8.0:
                continue
            if mint in desc_map and not mkt.description:
                mkt.description = desc_map[mint]
            conv_map = self._recent_buys_2h.get(mint) or {}
            unique_wallets = max(len({e["wallet"] for e in evts}), len(conv_map))
            conf = min(0.98, (0.90 if unique_wallets >= 2 else 0.68) + 0.04 * max(0, unique_wallets - 2))
            labels = ", ".join(sorted({v[0] for v in conv_map.values()} | {e["label"] for e in evts}))
            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mint,
                    symbol=mkt.symbol,
                    name=mkt.name,
                    side="BUY",
                    confidence=round(conf, 3),
                    source=evts[0]["source"],
                    reason=f"Smart wallet BUY ({unique_wallets} wallet(s) in 2h: {labels})",
                    market=mkt,
                    timestamp=now,
                    metadata={"wallet_convergence": unique_wallets, "wallet_labels": labels},
                )
            )

        # 2. Direct smart-wallet SELL signals (triggers exits if we hold that mint)
        for mint, evts in sells_by_mint.items():
            mkt = market_map.get(mint) or TokenMarketData(mint=mint, symbol=mint[:6], name=mint[:6])
            labels = ", ".join(sorted({e["label"] for e in evts}))
            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mint,
                    symbol=mkt.symbol,
                    name=mkt.name,
                    side="SELL",
                    confidence=0.90,
                    source=evts[0]["source"],
                    reason=f"Smart wallet EXIT ({labels})",
                    market=mkt,
                    timestamp=now,
                    metadata={"wallet_labels": labels},
                )
            )

        # 3. On-chain accumulation flow signals (strong buy/sell imbalance + sustained liquidity/volume)
        already_signaled = set(buys_by_mint.keys())
        for mint in flow_mints:
            if mint in already_signaled:
                continue
            mkt = market_map.get(mint)
            if not mkt:
                continue
            if mint in desc_map and not mkt.description:
                mkt.description = desc_map[mint]
            bs_5m = mkt.buys_5m / max(mkt.sells_5m, 1)
            bs_1h = mkt.buys_1h / max(mkt.sells_1h, 1)
            vol_accel = mkt.volume_5m_usd / max(mkt.volume_1h_usd / 12.0, 1.0)
            # Pre-filter thin pools, high-fee bonding curves, blow-off spikes, and wash-trade churn
            # (still scanned by guardrails if direct smart-wallet BUYs hit them)
            if mkt.liquidity_usd < 100_000.0:
                continue
            dex_lower = (mkt.dex_id or "").lower()
            if "pump" in dex_lower or "moonshot" in dex_lower:
                continue
            txns_5m = mkt.buys_5m + mkt.sells_5m
            avg_usd_per_txn = mkt.volume_5m_usd / max(txns_5m, 1)
            if avg_usd_per_txn > 2_500.0:  # wash-trade / single-whale churn proxy
                continue
            if abs(mkt.price_change_5m_pct) > 12.0:  # avoid chasing parabolic 5m spikes
                continue
            # Only trigger on steady organic accumulation (cap vol_accel <= 4.0 to dodge 7x+ blow-off tops like ASC)
            if bs_5m >= 1.15 and bs_1h >= 1.05 and mkt.volume_5m_usd >= 2500 and (0.9 <= vol_accel <= 4.0):
                conf = (
                    0.30 * min(1.0, bs_5m / 2.2)
                    + 0.25 * min(1.0, bs_1h / 1.8)
                    + 0.25 * min(1.0, vol_accel / 2.5)
                    + 0.20 * min(1.0, mkt.liquidity_usd / 100_000.0)
                )
                conf = round(max(0.0, min(0.92, conf)), 3)
                if conf >= 0.50:
                    signals.append(
                        StrategySignal(
                            strategy=self.NAME,
                            mint=mint,
                            symbol=mkt.symbol,
                            name=mkt.name,
                            side="BUY",
                            confidence=conf,
                            source="onchain_flow_radar",
                            reason=(
                                f"Accumulation flow | B/S5m={bs_5m:.2f} | "
                                f"B/S1h={bs_1h:.2f} | volAccel={vol_accel:.2f}x"
                            ),
                            market=mkt,
                            timestamp=now,
                            metadata={"wallet_convergence": 0, "vol_accel": round(vol_accel, 2)},
                        )
                    )

        # Keep direct wallet signals on top
        signals.sort(
            key=lambda s: (
                s.side == "SELL",
                s.metadata.get("wallet_convergence", 0) > 0,
                s.confidence,
            ),
            reverse=True,
        )
        # Prevent excessive seen-sig memory growth
        if len(self._seen_signatures) > 2000:
            self._seen_signatures = set(list(self._seen_signatures)[-1000:])

        return signals[:10], wallet_events
