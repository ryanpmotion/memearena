# MemeArena Run #1 Post-Mortem & v2 Upgrades

**Run Window:** `2026-12-26 23:24:26` → `2026-12-27 01:13:55` (~1h 49m, 330 equity snapshots)

## 1. Head-to-Head Results

| Metric | Social Media Scraper | Smart-Money Tracker |
|---|---:|---:|
| Starting Bankroll | $100.00 | $100.00 |
| **Final Equity** | **$99.82 (-0.18%)** | **$101.36 (+1.36%) — WINNER** |
| Closed Trades | 7 (3W / 4L) | 6 (3W / 3L) |
| Win Rate | 42.9% | 50.0% |
| Gross Wins | +$9.68 | +$10.43 |
| Gross Losses | -$9.87 | -$9.07 |
| Avg Win / Avg Loss | $3.23 / $2.47 | $3.48 / $3.02 |
| Reward:Risk | 1.31 | 1.15 |
| Profit Factor | 0.98 | 1.15 |
| Expectancy / Trade | -$0.026 | +$0.226 |
| Total Fees Paid | $1.22 | $1.14 |
| Avg Slippage | 49.4 bps | 50.2 bps |
| Exits | 4 SL, 2 TP, 1 Trail | 3 SL, 2 TP, 1 Trail |

## 2. Is a ~50% Win Rate Low?

**No — in meme coins, 43–50% win rate is completely normal (even strong).**
What actually decides whether you make money is **Expectancy**:

`Expectancy = (Win Rate × Avg Win) - (Loss Rate × Avg Loss) - Fees`

- Without fees, `social_media` would have finished **`+$1.04`** instead of **`-$0.18`**.
- `smart_money` earned `+$2.50` before fees, and **$1.14 (46%) went to DEX swap fees**.
- Worse, **one single gap-down rug (`1SOL`)** crashed straight past the `-22%` stop-loss to **`-60.7%` / `-61.0%`** between 35-second poll cycles — wiping out **`-$4.15` (social) and `-$4.96` (smart)** in one shot.

## 3. What We Did Wrong (Observed Bugs & Weaknesses)

1. **Slow exit monitoring (35s poll loop):** Open positions were only marked-to-market once per discovery cycle. In Solana meme coins, a rug flushes in seconds — turning a `-22%` stop into a `-61%` loss (`1SOL`).
2. **All-or-nothing exits (no Partial TP / Breakeven lock):**
   - `Rogalik` (smart) peaked at `+42.6%` and gave back `31.9%` to exit at `+10.7%`.
   - `Hedwig` (social) peaked at `+46.2%` and gave back `22.7%` to exit at `+23.5%`.
3. **No Liquidity-Drop / Rug-Guard exit:** We checked liquidity at *entry*, never tracked `peak_liquidity_usd` while holding.
4. **No Stall / Momentum-Decay exit:** Holding stagnant bags up to 180 minutes wastes slots and exposes capital to rugs.
5. **High strategy correlation:** Both strategies traded the exact same tokens (`Rogalik`, `Hedwig`, `$1PILLY`, `ROLLY`, `1SOL`) because both pulled heavily from DexScreener boosts/profiles.
6. **Thin-pool exposure:** `$15k` minimum liquidity allowed volatile micro-pools that flash-dump hard.

## 4. Lessons Applied from Top GitHub Repos & YouTube Guides

- **`lasersell/lasersell` (Solana exit infra):**
  - **Breakeven Stop Lock:** Once `+22%` up, automatically ratchet stop-loss to `entry * 1.03` (covers round-trip fees + slippage).
  - **Multi-level Partial Take-Profit:** Sell **50%** at **TP1 (`+40%`)**, lock stop at breakeven+fees, leave the 50% "moonbag" to ride to **TP2 (`+100%`)** or trailing stop (`16%` below peak).
  - **Liquidity-Drop / Rug Guard:** Track `peak_liquidity_usd`; if liquidity drops **>= 30%** from peak, trigger immediate `LIQUIDITY_DROP_EXIT`.
- **`nullfox/foxhole` (Solana execution engine):**
  - **Stall / Velocity-Decay Exit:** If held `>= 12 min` with `< +2%` return and dying `5m` volume, close early to free capital.
- **`freqtrade/freqtrade` (`protections` & execution hygiene):**
  - **Asymmetric Cooldowns & Pair Lockout:** 3-hour lockout after a `STOP_LOSS`; 24-hour blacklist after a `LIQUIDITY_DROP_EXIT` rug event.
  - **Fast Exit Monitor:** Separate 8-second exit-only monitoring loop decoupled from the 35-second discovery scan.
  - **Expectancy & Profit Factor Metrics:** First-class tracking on the live dashboard instead of staring only at Win Rate.
- **Capital & Anti-FOMO Tuning:**
  - Raised `min_liquidity_usd` from `$15,000` → **`$30,000`** to cut thin-pool flash dumps.
  - Tightened `max_rugcheck_score` from `3500` → **`2500`**.
  - Added strategy-differentiated entry logic so `smart_money` emphasizes strong multi-timeframe accumulation & `social_media` requires stronger social + buy velocity confirmation.
