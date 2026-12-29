from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

HELIUS_API_KEY = os.getenv("HELIUS_API_KEY", "").strip()
SOLANA_RPC_URL = os.getenv("SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com").strip()
WALLETS_PATH = BASE_DIR / "data" / "smart_wallets.json"

WSOL = "So11111111111111111111111111111111111111112"
STABLES = {
    WSOL,
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
}


async def mine_wallets(min_liquidity: float = 100_000.0, max_wallets: int = 8) -> list[dict[str, Any]]:
    if not HELIUS_API_KEY:
        raise RuntimeError("HELIUS_API_KEY is required in .env to mine live Solana wallets")

    async with httpx.AsyncClient(timeout=14.0) as c:
        # 1. Prefer organic high-liquidity Raydium/Orca/Meteora pools (NOT paid promo boosts!)
        # Boosted tokens attract exit-liquidity manipulators and flip bots.
        pairs: list[dict[str, Any]] = []
        allowed_dex = {"raydium", "orca", "meteora"}
        for q in ("SOL", "raydium", "orca", "meteora"):
            sr = await c.get("https://api.dexscreener.com/latest/dex/search", params={"q": q})
            if sr.status_code == 200:
                pairs.extend(
                    p
                    for p in (sr.json().get("pairs") or [])
                    if str(p.get("chainId", "")).lower() == "solana"
                    and str(p.get("dexId", "")).lower() in allowed_dex
                    and float((p.get("liquidity") or {}).get("usd") or 0.0) >= min_liquidity
                )

        # Deduplicate by pair address, highest 1h volume first
        seen_pairs: set[str] = set()
        unique_pairs: list[dict[str, Any]] = []
        for p in sorted(pairs, key=lambda x: float((x.get("volume") or {}).get("h1") or 0.0), reverse=True):
            pa = str(p.get("pairAddress") or "")
            if pa and pa not in seen_pairs:
                seen_pairs.add(pa)
                unique_pairs.append(p)

        candidates: list[dict[str, Any]] = []
        seen_wallets: set[str] = set()
        for p in unique_pairs[:14]:
            pair_addr = str(p.get("pairAddress"))
            sym = str((p.get("baseToken") or {}).get("symbol") or "?")
            liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
            rr = await c.post(
                SOLANA_RPC_URL,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getSignaturesForAddress",
                    "params": [pair_addr, {"limit": 25}],
                },
            )
            sigs = [s["signature"] for s in (rr.json().get("result") or []) if not s.get("err")][:12]
            if not sigs:
                continue
            er = await c.post(
                f"https://api.helius.xyz/v0/transactions?api-key={HELIUS_API_KEY}",
                json={"transactions": sigs},
            )
            if er.status_code != 200:
                continue
            for tx in (er.json() or []):
                fp = str(tx.get("feePayer") or "")
                if not fp or fp in seen_wallets or len(fp) < 32:
                    continue
                seen_wallets.add(fp)
                if tx.get("type") == "SWAP" or tx.get("tokenTransfers"):
                    candidates.append({"address": fp, "pool": sym, "liq": liq})

        # 2. Vet each candidate wallet via fast Helius /transactions?limit=15 (no type=SWAP timeout)
        vetted: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates[:60]):
            w = cand["address"]
            try:
                vr = await c.get(
                    f"https://api.helius.xyz/v0/addresses/{w}/transactions",
                    params={"api-key": HELIUS_API_KEY, "limit": 15},
                )
                if vr.status_code != 200:
                    continue
                txs = vr.json() or []
            except Exception:
                continue

            swap_mints: set[str] = set()
            buys_mints: set[str] = set()
            sells_mints: set[str] = set()
            buy_ts: dict[str, list[float]] = {}
            sell_ts: dict[str, list[float]] = {}
            swap_cnt = 0
            buy_cnt = 0
            sell_cnt = 0
            for t in txs:
                ts = float(t.get("timestamp") or 0.0)
                if t.get("type") == "SWAP" or t.get("tokenTransfers"):
                    swap_cnt += 1
                    for tr in (t.get("tokenTransfers") or []):
                        m = str(tr.get("mint") or "")
                        if not m or m in STABLES:
                            continue
                        swap_mints.add(m)
                        if str(tr.get("toUserAccount") or "") == w:
                            buy_cnt += 1
                            buys_mints.add(m)
                            if ts > 0:
                                buy_ts.setdefault(m, []).append(ts)
                        elif str(tr.get("fromUserAccount") or "") == w:
                            sell_cnt += 1
                            sells_mints.add(m)
                            if ts > 0:
                                sell_ts.setdefault(m, []).append(ts)

            # Reject high-frequency arbitrage / flip bots: overlap >= 2, >=14/15 swaps across >=12 tokens,
            # OR any buy-sell round-trip inside 15 minutes (900s).
            arb_overlap = len(buys_mints & sells_mints)
            min_flip_sec = float("inf")
            for m in (buys_mints & sells_mints):
                for bt in buy_ts.get(m, []):
                    for st in sell_ts.get(m, []):
                        min_flip_sec = min(min_flip_sec, abs(st - bt))
            if arb_overlap >= 2 or (swap_cnt >= 14 and len(swap_mints) >= 12) or min_flip_sec < 900.0:
                continue

            # Filter for active multi-token human/desk traders (not dead, not single-token devs)
            if swap_cnt >= 3 and len(swap_mints) >= 2 and (buy_cnt + sell_cnt) >= 2:
                vetted.append(
                    {
                        "address": w,
                        "label": f"Mined Alpha {cand['pool']} #{len(vetted)+1}",
                        "weight": round(min(1.3, 0.8 + 0.1 * len(swap_mints)), 1),
                        "enabled": True,
                        "notes": (
                            f"Live-mined from ${cand['pool']} (${cand['liq']:,.0f} LP) via Helius: "
                            f"{swap_cnt}/15 swaps across {len(swap_mints)} tokens ({buy_cnt}B/{sell_cnt}S)"
                        ),
                        "_score": swap_cnt + len(swap_mints) * 2,
                    }
                )
            if len(vetted) >= max_wallets:
                break

        vetted.sort(key=lambda x: x["_score"], reverse=True)
        for v in vetted:
            v.pop("_score", None)
        return vetted


async def main() -> None:
    wallets = await mine_wallets()
    print(f"MINED_VETTED_WALLETS: {len(wallets)}")
    print(json.dumps(wallets, indent=2))
    if wallets:
        payload = {
            "description": "Live-mined active Solana meme-coin trader wallets (vetted via Helius Enhanced TXs). Replace/prune regularly based on realized PnL.",
            "wallets": wallets,
        }
        WALLETS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {len(wallets)} wallets to {WALLETS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
