# MajorArena Lab v4 — 730-Day (2-Year) 4h Backtest Report
- **Universe**: 16 majors | **Data Span**: 2024-11-24 to 2026-12-29 (4590 4h bars, ~764.8d total / 729.8d evaluated post-EMA200 warmup)
- **Execution Model**: Zero lookahead (`signal[t]` close -> fill `open[t+1]`), SL-first intra-bar (gap-clamped), `$12` notional/trade
- **BTC 4h Macro Regime**: BULL `34.2%` | CHOP `19.0%` | BEAR `46.8%`
- **IS / OOS Split**: IS `2024-12-29 -> 2025-12-29` | OOS `2025-12-29 -> 2026-12-29`

## 1. Strategy Tournament (0.10% RT Maker Fee)
| Strategy | Group | Dir | N | Tr/d | WR% | Net $ | PF | ExTop2 PF | IS Net | OOS Net | MaxDD% | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `chop_squeeze_breakout_4h` | CANDIDATE_CHOP | LONG/SHORT | 301 | 0.41 | 34.2% | `$+38.15` | 1.69 | 1.43 | `$+21.53` | `$+16.62` | 17.4% | **WATCH** |
| `donch_kc_4h_bull` | LIVE_BULL | LONG | 337 | 0.46 | 38.0% | `$+24.35` | 1.22 | 1.08 | `$-5.78` | `$+30.12` | 26.5% | **WATCH** |
| `donch_turtle_4h_bull` | LIVE_BULL | LONG | 440 | 0.60 | 35.0% | `$+19.62` | 1.13 | 1.03 | `$-6.55` | `$+26.17` | 31.0% | **WATCH** |
| `donch_turtle_4h_nb` | BASELINE | LONG | 729 | 1.00 | 31.6% | `$+16.79` | 1.08 | 1.00 | `$-0.76` | `$+17.55` | 40.7% | **REJECT** |
| `bear_short_donch_4h` | CANDIDATE_BEAR | SHORT | 674 | 0.92 | 37.8% | `$+7.22` | 1.04 | 1.00 | `$-14.03` | `$+21.24` | 24.1% | **REJECT** |
| `short_ema_pb_4h_bear` | LIVE_BEAR_REF | SHORT | 875 | 1.20 | 28.5% | `$-9.41` | 0.96 | 0.94 | `$-32.97` | `$+23.56` | 50.8% | **REJECT** |
| `bear_short_ema_pullback_4h` | CANDIDATE_BEAR | SHORT | 1154 | 1.58 | 20.5% | `$-25.27` | 0.91 | 0.88 | `$-39.98` | `$+14.70` | 54.8% | **REJECT** |
| `paxg_safe_haven_bear_4h` | CANDIDATE_BEAR | LONG | 89 | 0.12 | 29.2% | `$+0.68` | 1.12 | 0.78 | `$+2.41` | `$-1.74` | 1.7% | **REJECT** |
| `btc_eth_sol_rsi2_chop_4h` | CANDIDATE_CHOP | LONG | 227 | 0.31 | 63.4% | `$-5.72` | 0.78 | 0.72 | `$-6.42` | `$+0.71` | 10.9% | **REJECT** |
| `ema_pullback_4h` | BASELINE | LONG | 662 | 0.91 | 22.5% | `$-39.74` | 0.79 | 0.70 | `$-41.69` | `$+1.95` | 62.0% | **REJECT** |

## 2. Combined BULL + BEAR Portfolio Gate
- **Gate NOT MET**: No BEAR strategy achieved both `ExTop2 PF > 1.15` and `OOS Net > 0` over the 730-day window; `bull_turtle_plus_bear_short` omitted.

## 3. Fee Sensitivity — Top 2 Standalone Winners (0.10% RT Maker vs 0.20% RT Taker)
| Strategy | Fee Tier | N | WR% | Net $ | PF | ExTop2 PF | IS Net | OOS Net | MaxDD% | Drag% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chop_squeeze_breakout_4h` | 0.10% Maker | 301 | 34.2% | `$+38.15` | 1.69 | 1.43 | `$+21.53` | `$+16.62` | 17.4% | 3.8% |
| `chop_squeeze_breakout_4h` | 0.20% Taker | 301 | 33.6% | `$+34.54` | 1.60 | 1.35 | `$+19.73` | `$+14.81` | 18.9% | 7.6% |
| `donch_kc_4h_bull` | 0.10% Maker | 337 | 38.0% | `$+24.35` | 1.22 | 1.08 | `$-5.78` | `$+30.12` | 26.5% | 2.9% |
| `donch_kc_4h_bull` | 0.20% Taker | 337 | 38.0% | `$+20.30` | 1.18 | 1.04 | `$-8.09` | `$+28.40` | 28.0% | 5.8% |

## 4. Promotion Gate Criteria
- **PROMOTE**: `N >= 30`, `PF >= 1.25`, `ExTop2 PF > 1.15`, `IS Net > 0`, `OOS Net > 0`, `MaxDD <= 16.0%`, and `Taker 0.20% PF >= 1.10`.
- **WATCH**: `Net $ > 0`, `PF >= 1.10`, `ExTop2 PF >= 1.00`, missing one stability/sample/fee gate.
- **REJECT**: Fails profitability, PF, or ExTop2 PF floors.
