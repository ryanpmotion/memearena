# MemeArena — Dual-Strategy Solana Meme Coin Paper Trader

Real-time head-to-head paper trading arena comparing two independent strategies, each starting with **$100.00**:

1. **Social Media Scraper (`social_media`)**: Scans live DexScreener token profiles & boosts (social links + descriptions), Reddit public feeds (`r/SolanaMemeCoins`, `r/CryptoMoonShots`), and optionally X (Twitter) API v2 when `X_BEARER_TOKEN` is configured.
2. **Smart-Money Wallet Tracker (`smart_money`)**: Tracks curated Solana wallets in `data/smart_wallets.json` via free public Solana RPC (or Helius Enhanced Transactions when `HELIUS_API_KEY` is configured), plus live on-chain DEX accumulation flow.

## Hard Guardrails & Prompt-Injection Shield

- **Adversarial Description Shield (`src/security/sanitizer.py`)**: Every token name, symbol, description, tweet, and post is NFKC-normalized, stripped of zero-width/invisible/control/HTML characters, and scanned for instruction overrides, jailbreaks, bankroll-drain commands, stop-loss tampering, fake JSON tool calls, base64 blobs, and wallet-drainer cues.
- **Deterministic Execution (`src/risk/guardrails.py`)**: Even if a sneaky line evades regexes, external text **never** controls sizing, slippage, stop-loss, or approval. All limits are frozen in code (`RiskConfig`):
  - Max position size: **8%** (`$8` on `$100`)
  - Max portfolio deployed: **40%** (`>=60%` always in cash reserve)
  - Max open positions: **5** per strategy
  - Daily loss circuit breaker: **-12%**
  - Consecutive loss cooldown: **4** straight losses -> 30m pause
  - Hard stop-loss **-22%**, Take-profit **+55%**, Trailing stop **+25% / -14%**, Time stop **180m**
  - On-chain **RugCheck** verification (fail-closed): rejects active mint/freeze authority, high rug score, extreme top-10/single-holder concentration.
  - Realistic simulated fills: DEX swap fee (`1.0%`), Solana priority/network fee (`$0.02`), and liquidity-proportional slippage (capped at `3.0%`).

## Quick Start

```bash
cp .env.example .env   # optional: add X_BEARER_TOKEN or HELIUS_API_KEY
.venv/bin/python run.py
```

Open **http://127.0.0.1:8787** to view the live head-to-head dashboard, equity curve, open positions, blocked events, wallet tracker, and Prompt-Injection Shield Lab.

## Tests

```bash
.venv/bin/python -m pytest -v
```
