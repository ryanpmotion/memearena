# Lab v7 & v8 — 208-Day Multi-Regime Quantitative Breakthrough Report

- **Dataset:** `27` Solana majors & meme coins (`SOL, BONK, WIF, BOME, PENGU, TRUMP, JUP, RAY, ORCA, ACT, AIXBT, PYTH, JTO, PNUT, MEME, FLOKI, PEPE, DOGE, WLD, SUI, MEW, GOAT, MOODENG, POPCAT, FARTCOIN, PIPPIN, SPX`)
- **History:** **`208.2` days (`130,774` completed `1h` bars)** via free Binance Vision + OKX APIs
- **SOL Macro Regimes:** **BULL `26.5%` | CHOP `39.3%` | BEAR `34.1%`**
- **Simulation Discipline:** No lookahead (`signal[t] -> fill open[t+1]`), conservative `SL-first` intra-bar fills, `ExTop2` outlier stripping, 4-fold chronological split.

## 1. Old Live 1h Strategies — EXPOSED Over 208 Days (DEX `0.90%` RT)
| Old Strategy | N | WR% | Net $ | PF | Fee Drag% | Max DD% |
|---|---:|---:|---:|---:|---:|---:|
| `BASE_pb_reclaim_1h` | 637 | 45.2% | `-$54.77` | `0.58` | `56.3%` | `56.3%` |
| `BASE_bb_reclaim_1h` | 1185 | 45.6% | `-$110.14` | `0.55` | `57.2%` | `110.2%` |
| `BASE_rsi_swing_1h` | 2018 | 48.2% | `-$198.51` | `0.50` | `62.7%` | `196.6%` |

*Verdict:* The old 1h strategies looked good only on a lucky 10-day bullish window. Over 208 multi-regime days, fee drag (56–63%) destroys them.

## 2. New Regime-Adaptive Champions (208.2 Days, `405` Trades)

### A. Solana DEX AMM Costs (`0.90%` RT + `$0.02` gas)
| Strategy | N | WR% | Net $ | PF | Fee Drag% | DD% | ExTop2 $ (PF) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`donch_kc_4h` (BULL-only)** | **90** | **47.8%** | **`+$11.88`** | **`1.56`** | **`22.5%`** | **`5.4%`** | **`+$6.94` (`1.34`)** | **PROMOTE** |
| **`rsi_swing_4h` (no BEAR)** | **270** | **51.5%** | **`+$19.06`** | **`1.32`** | `26.9%` | `16.2%` | **`+$0.42` (`1.01`)** | **PROMOTE** |
| **`nfi_bull_1h` (BULL-only)** | **21** | **81.0%** | **`+$1.88`** | **`1.72`** | `32.1%` | **`1.1%`** | **`+$0.60` (`1.23`)** | **PROMOTE** |
| `sma_ewo_bull_1h` (BULL-only) | 24 | 66.7% | `+$0.87` | `1.48` | `52.1%` | `1.5%` | `-$0.19` (`0.89`) | WATCH (fee-sensitive) |
| **`ALL_4_COMBINED`** | **405** | **53.1%** | **`+$33.69`** | **`1.40`** | `26.7%` | `13.9%` | **`+$15.65` (`1.20`)** | — |

### B. Limit-Order / CEX Maker Costs (`0.30%` RT, `$0.00` gas — Same Signals!)
| Strategy | N | WR% | Net $ | PF | Fee Drag% | DD% | ExTop2 $ (PF) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`donch_kc_4h`** | 90 | 52.2% | **`+$18.06`** | **`2.00`** | **`5.9%`** | **`4.3%`** | **`+$12.76` (`1.74`)** | **PROMOTE** |
| **`rsi_swing_4h`** | 270 | 57.8% | **`+$37.55`** | **`1.73`** | **`7.0%`** | **`10.0%`** | **`+$17.01` (`1.36`)** | **PROMOTE** |
| **`nfi_bull_1h`** | 21 | 81.0% | **`+$3.32`** | **`2.42`** | **`8.4%`** | **`0.9%`** | **`+$1.83` (`1.78`)** | **PROMOTE** |
| **`sma_ewo_bull_1h`** | 24 | 70.8% | **`+$2.51`** | **`2.89`** | **`13.6%`** | **`1.0%`** | **`+$1.22` (`1.92`)** | **PROMOTE** |
| **`ALL_4_COMBINED`** | **405** | **58.5%** | **`+$61.44`** | **`1.84`** | **`7.0%`** | **`10.7%`** | **`+$40.83` (`1.62`)** | — |

## 3. Honest Capital Math for `$10–$20/day` (`$300–$600/month`)
*(Compounded portfolio simulation, max 1 position per coin, realistic regime routing across BULL/CHOP/BEAR)*

| Mode (`pos% / maxExp%`) | Taken | End Eq (`$100`) | Daily% | Max DD% | Cap for `$10/d` | Cap for `$20/d` |
|---|---:|---:|---:|---:|---:|---:|
| Limit/CEX `8% / 40%` | 173 | `$114.41` (`+14.4%`) | `+0.065%/d` | `6.1%` | `~$15,468` | `~$30,935` |
| Limit/CEX `12% / 60%` | 173 | `$121.60` (`+21.6%`) | `+0.094%/d` | `9.1%` | `~$10,646` | `~$21,291` |
| Limit/CEX `16% / 80%` | 173 | `$128.71` (`+28.7%`) | `+0.121%/d` | `12.0%` | `~$8,247` | `~$16,493` |

**Two crucial truths from the data:**
1. **Execution venue cuts fee drag 4× (`26.7% -> 7.0%`)**, boosting `ALL_4_COMBINED` net profit from **`+$33.69` → `+$61.44` (`PF 1.40 → 1.84`)**.
2. **Realistic, non-gambling returns** on a balanced 208-day market (34% bear!) are **~`+0.07%` to `+0.12%/day` compounded (`~2.0–3.7%/mo`, `~28–55%/yr`!)** with **6–12% max DD**. Making `$10–$20/day` on `$100` (`+10–20%/day` = `3,000%–7,000%/yr` uncompounded) is mathematically impossible without blowing up the account.
