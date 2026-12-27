"""Real-data Solana OHLCV Backtest Lab.

Fetches & caches real historical 15m Solana DEX candles from GeckoTerminal
(free public API, polite rate limiting) across a diverse universe of liquid
Raydium/Orca/Meteora pools (both winners and losers/pullbacks), then runs
head-to-head walk-forward backtests with realistic DEX fees & slippage.

Usage:
    .venv/bin/python -m src.research.backtest_lab --pools 22 --timeframe 15
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "ohlcv_cache"
RESULTS_PATH = ROOT / "data" / "backtest_results_latest.json"
REPORT_PATH = ROOT / "data" / "backtest_report_latest.md"

LOW_FEE_DEXES = ("raydium", "orca", "meteora")
USER_AGENT = "MemeArenaResearchLab/1.0"
GECKO_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json;version=20230203",
}

# Realistic execution costs matching src/config.py (Raydium/Orca/Meteora)
SWAP_FEE_PCT = 0.0025        # 25 bps per leg
BASE_SLIPPAGE_PCT = 0.0020   # 20 bps per leg on >= $50k LP
NET_FEE_USD = 0.01           # $0.01 per leg
STARTING_BANKROLL = 100.0
POSITION_PCT = 0.08          # 8% of equity ($8 on $100)
MAX_OPEN_POSITIONS = 5


@dataclass
class Candle:
    ts: float
    o: float
    h: float
    l: float
    c: float
    v: float


@dataclass
class PoolMeta:
    pair_address: str
    symbol: str
    mint: str
    dex: str
    liquidity_usd: float
    volume_24h_usd: float


@dataclass
class ExitConfig:
    stop_loss_pct: float = 0.14
    partial_tp1_pct: float = 0.30
    partial_tp1_frac: float = 0.50
    breakeven_act_pct: float = 0.16
    breakeven_buf_pct: float = 0.025
    trail_act_pct: float = 0.22
    trail_dist_pct: float = 0.12
    take_profit_pct: float = 0.90
    max_hold_bars: int = 48  # 48 * 15m = 12h
    cooldown_bars: int = 12  # 3h


@dataclass
class TradeResult:
    strategy: str
    symbol: str
    entry_idx: int
    exit_idx: int
    entry_ts: float
    exit_ts: float
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    pnl_pct: float
    reason: str
    split: str  # "IS" or "OOS"


# ---------------------------------------------------------------------------
# Data Discovery & Cached Fetching
# ---------------------------------------------------------------------------

def discover_pools(target_count: int = 22, min_lp: float = 50_000.0) -> list[PoolMeta]:
    """Discover a diverse basket of liquid Solana pools from DexScreener search."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = CACHE_DIR / "pool_universe.json"
    if meta_cache.exists() and (time.time() - meta_cache.stat().st_mtime) < 6 * 3600:
        raw = json.loads(meta_cache.read_text())
        if len(raw) >= min(target_count, 16):
            return [PoolMeta(**r) for r in raw[:target_count]]

    # Query a broad mix of meme tickers + DEX venues to capture trending, mature, and choppy pools
    queries = [
        "BONK", "WIF", "POPCAT", "FARTCOIN", "BOME", "MEW", "PNUT", "MOODENG",
        "AI16Z", "JUP", "RAY", "PENGU", "TRUMP", "GOAT", "ACT", "GRIFFAIN",
        "SOLC", "PIPPIN", "GIGA", "SPX", "RETARDIO", "FWOG", "CHILLGUY", "MOG",
    ]
    best_by_mint: dict[str, PoolMeta] = {}
    skip_symbols = {"SOL", "WSOL", "USDC", "USDT", "JitoSOL", "mSOL", "bSOL", "ETH", "WBTC", "cbBTC"}

    with httpx.Client(timeout=12.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        for q in queries:
            try:
                r = client.get("https://api.dexscreener.com/latest/dex/search", params={"q": q})
                if r.status_code != 200:
                    continue
                for p in (r.json().get("pairs") or []):
                    if str(p.get("chainId", "")).lower() != "solana":
                        continue
                    dex = str(p.get("dexId") or "").lower()
                    if not any(d in dex for d in LOW_FEE_DEXES):
                        continue
                    base = p.get("baseToken") or {}
                    quote = p.get("quoteToken") or {}
                    sym = str(base.get("symbol") or "").strip()
                    qsym = str(quote.get("symbol") or "").upper()
                    if not sym or sym.upper() in skip_symbols:
                        continue
                    if qsym not in ("SOL", "WSOL", "USDC", "USDT"):
                        continue
                    liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
                    vol24 = float((p.get("volume") or {}).get("h24") or 0.0)
                    if liq < min_lp or vol24 < 50_000.0:
                        continue
                    mint = str(base.get("address") or "").strip()
                    pair_addr = str(p.get("pairAddress") or "").strip()
                    if len(mint) < 32 or len(pair_addr) < 32:
                        continue
                    # Pick most active liquid pool per mint
                    score = vol24 * min(liq, 500_000.0)
                    prev = best_by_mint.get(mint)
                    if prev is None or score > prev.volume_24h_usd * min(prev.liquidity_usd, 500_000.0):
                        best_by_mint[mint] = PoolMeta(
                            pair_address=pair_addr,
                            symbol=sym,
                            mint=mint,
                            dex=dex,
                            liquidity_usd=liq,
                            volume_24h_usd=vol24,
                        )
            except Exception:
                continue
            time.sleep(0.25)

    pools = sorted(best_by_mint.values(), key=lambda x: x.volume_24h_usd, reverse=True)
    # Deduplicate by symbol (keep highest volume)
    dedup: dict[str, PoolMeta] = {}
    for pm in pools:
        if pm.symbol.upper() not in dedup:
            dedup[pm.symbol.upper()] = pm
    result = list(dedup.values())
    meta_cache.write_text(json.dumps([pm.__dict__ for pm in result], indent=2))
    return result[:target_count]


def fetch_pool_ohlcv(pair_address: str, aggregate: int = 15, limit: int = 1000) -> list[Candle]:
    """Fetch & cache real historical Solana OHLCV candles from GeckoTerminal."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{pair_address}_{aggregate}m.json"
    if cache_file.exists():
        rows = json.loads(cache_file.read_text())
        if len(rows) >= 120:
            return [Candle(ts=r[0], o=r[1], h=r[2], l=r[3], c=r[4], v=r[5]) for r in rows]

    url = f"https://api.geckoterminal.com/api/v2/networks/solana/pools/{pair_address}/ohlcv/minute"
    for attempt in range(3):
        try:
            with httpx.Client(timeout=15.0, headers=GECKO_HEADERS, follow_redirects=True) as client:
                r = client.get(url, params={"aggregate": aggregate, "limit": limit})
            if r.status_code == 429:
                wait = max(12.0, float(r.headers.get("Retry-After") or (15 * (attempt + 1))))
                print(f"  [429] rate-limited on {pair_address[:8]}, sleeping {wait:.0f}s...")
                time.sleep(wait)
                continue
            if r.status_code != 200:
                print(f"  [skip] {pair_address[:8]} HTTP {r.status_code}")
                return []
            rows = (((r.json().get("data") or {}).get("attributes") or {}).get("ohlcv_list") or [])
            rows = list(reversed(rows))  # oldest -> newest
            if len(rows) >= 120:
                cache_file.write_text(json.dumps(rows))
            return [Candle(ts=x[0], o=x[1], h=x[2], l=x[3], c=x[4], v=x[5]) for x in rows]
        except Exception as exc:
            print(f"  [err] {pair_address[:8]}: {exc}")
            time.sleep(3.0)
    return []


# ---------------------------------------------------------------------------
# Fast Indicator Helpers (pure Python stdlib, zero external bloat)
# ---------------------------------------------------------------------------

def ema_series(vals: list[float], period: int) -> list[float]:
    if not vals:
        return []
    k = 2.0 / (period + 1.0)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def sma_series(vals: list[float], period: int) -> list[float]:
    out = [0.0] * len(vals)
    s = 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= period:
            s -= vals[i - period]
        if i >= period - 1:
            out[i] = s / period
        else:
            out[i] = s / (i + 1)
    return out


def tr_series(candles: list[Candle]) -> list[float]:
    out: list[float] = []
    for i, c in enumerate(candles):
        if i == 0:
            out.append(max(0.0, c.h - c.l))
        else:
            pc = candles[i - 1].c
            out.append(max(c.h - c.l, abs(c.h - pc), abs(c.l - pc)))
    return out


def atr_series(candles: list[Candle], period: int = 14) -> list[float]:
    trs = tr_series(candles)
    return ema_series(trs, period)


def rsi_series(closes: list[float], period: int = 14) -> list[float]:
    n = len(closes)
    out = [50.0] * n
    if n < period + 2:
        return out
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    avg_g = gains / period
    avg_l = losses / period
    out[period] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        g = max(d, 0.0)
        l = max(-d, 0.0)
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return out


def supertrend_bull_series(candles: list[Candle], period: int = 10, mult: float = 3.0) -> list[bool]:
    n = len(candles)
    if n < period + 2:
        return [False] * n
    atr = atr_series(candles, period)
    upper = [0.0] * n
    lower = [0.0] * n
    bull = [True] * n
    for i in range(n):
        hl2 = (candles[i].h + candles[i].l) * 0.5
        bu = hl2 + mult * atr[i]
        bl = hl2 - mult * atr[i]
        if i == 0:
            upper[i] = bu
            lower[i] = bl
            bull[i] = True
            continue
        prev_c = candles[i - 1].c
        upper[i] = bu if (bu < upper[i - 1] or prev_c > upper[i - 1]) else upper[i - 1]
        lower[i] = bl if (bl > lower[i - 1] or prev_c < lower[i - 1]) else lower[i - 1]
        if bull[i - 1]:
            bull[i] = candles[i].c >= lower[i]
        else:
            bull[i] = candles[i].c > upper[i]
    return bull


def precompute(candles: list[Candle]) -> dict[str, list[float | bool]]:
    closes = [c.c for c in candles]
    highs = [c.h for c in candles]
    lows = [c.l for c in candles]
    vols = [c.v for c in candles]
    n = len(candles)

    bb_up = [0.0] * n
    bb_lo = [0.0] * n
    bb_mid = sma_series(closes, 20)
    squeeze = [False] * n
    ema9 = ema_series(closes, 9)
    ema20 = ema_series(closes, 20)
    ema21 = ema_series(closes, 21)
    ema50 = ema_series(closes, 50)
    ema55 = ema_series(closes, 55)
    atr14 = atr_series(candles, 14)
    atr20 = atr_series(candles, 20)
    vol_sma20 = sma_series(vols, 20)
    rsi14 = rsi_series(closes, 14)
    st_bull = supertrend_bull_series(candles, 10, 3.0)
    st_bull_tight = supertrend_bull_series(candles, 10, 2.2)

    # Rolling 20-bar VWAP
    vwap20 = [0.0] * n
    for i in range(n):
        start = max(0, i - 19)
        pv = sum(((candles[j].h + candles[j].l + candles[j].c) / 3.0) * vols[j] for j in range(start, i + 1))
        vs = sum(vols[start : i + 1])
        vwap20[i] = pv / vs if vs > 0 else closes[i]

    for i in range(n):
        if i >= 19:
            win = closes[i - 19 : i + 1]
            m = bb_mid[i]
            var = sum((x - m) ** 2 for x in win) / 20.0
            sd = math.sqrt(max(var, 0.0))
            bb_up[i] = m + 2.0 * sd
            bb_lo[i] = m - 2.0 * sd
            kc_up = ema20[i] + 1.5 * atr20[i]
            kc_lo = ema20[i] - 1.5 * atr20[i]
            squeeze[i] = bb_up[i] < kc_up and bb_lo[i] > kc_lo
        else:
            bb_up[i] = closes[i]
            bb_lo[i] = closes[i]

    return {
        "c": closes,
        "h": highs,
        "l": lows,
        "v": vols,
        "ema9": ema9,
        "ema20": ema20,
        "ema21": ema21,
        "ema50": ema50,
        "ema55": ema55,
        "atr14": atr14,
        "vol_sma20": vol_sma20,
        "rsi14": rsi14,
        "bb_up": bb_up,
        "bb_lo": bb_lo,
        "squeeze": squeeze,
        "vwap20": vwap20,
        "st_bull": st_bull,
        "st_bull_tight": st_bull_tight,
    }


def _close_pos(c: Candle) -> float:
    rng = c.h - c.l
    return (c.c - c.l) / rng if rng > 0 else 0.5


# ---------------------------------------------------------------------------
# Candidate Strategies (10 distinct archetypes!)
# ---------------------------------------------------------------------------

StrategyFn = Callable[[list[Candle], dict[str, list[float | bool]], int], bool]


def strat_mean_reversion_dip(candles, ind, i) -> bool:
    """Baseline #1: Buy 4-bar (1h) flush (-4.5%..-35%) with stabilizing green candle."""
    if i < 20:
        return False
    c_now = candles[i]
    c_4 = candles[i - 4].c
    if c_4 <= 0:
        return False
    chg_1h = (c_now.c - c_4) / c_4
    chg_bar = (c_now.c - c_now.o) / max(c_now.o, 1e-12)
    return (-0.35 <= chg_1h <= -0.045) and (0.0 <= chg_bar <= 0.06) and (_close_pos(c_now) >= 0.55)


def strat_bb_kc_squeeze(candles, ind, i) -> bool:
    """Baseline #3: BB inside KC squeeze release + 1.5x vol expansion + strong close."""
    if i < 26:
        return False
    was_sqz = any(ind["squeeze"][i - 5 : i])
    breakout = candles[i].c > float(ind["bb_up"][i - 1])
    avg_v = float(ind["vol_sma20"][i - 1])
    vol_ok = avg_v > 0 and candles[i].v >= 1.5 * avg_v
    return was_sqz and breakout and vol_ok and (_close_pos(candles[i]) >= 0.55)


def strat_donchian_20_vol(candles, ind, i) -> bool:
    """Turtle/CTA 20-bar (5h) high breakout + EMA50 trend + 1.4x volume."""
    if i < 52:
        return False
    prev_high = max(c.h for c in candles[i - 20 : i])
    avg_v = float(ind["vol_sma20"][i - 1])
    return (
        candles[i].c > prev_high
        and candles[i].c > float(ind["ema50"][i])
        and avg_v > 0
        and candles[i].v >= 1.4 * avg_v
        and _close_pos(candles[i]) >= 0.60
    )


def strat_donchian_48_low_turn(candles, ind, i) -> bool:
    """Slower 48-bar (12h) high breakout — low turnover to crush fee drag."""
    if i < 55:
        return False
    prev_high = max(c.h for c in candles[i - 48 : i])
    avg_v = float(ind["vol_sma20"][i - 1])
    return (
        candles[i].c > prev_high
        and avg_v > 0
        and candles[i].v >= 1.25 * avg_v
        and _close_pos(candles[i]) >= 0.55
    )


def strat_ema_ribbon_pullback(candles, ind, i) -> bool:
    """EMA 9 > 21 > 55 aligned uptrend; buy pullback reclaim near EMA21."""
    if i < 60:
        return False
    e9, e21, e55 = float(ind["ema9"][i]), float(ind["ema21"][i]), float(ind["ema55"][i])
    pe9, pe21 = float(ind["ema9"][i - 1]), float(ind["ema21"][i - 1])
    if not (e9 > e21 > e55 and pe9 > pe21):
        return False
    touched_ema = candles[i - 1].l <= pe21 * 1.015 or candles[i].l <= e21 * 1.015
    reclaimed = candles[i].c > e21 and candles[i].c > candles[i].o and _close_pos(candles[i]) >= 0.60
    return touched_ema and reclaimed


def strat_vwap_volume_surge(candles, ind, i) -> bool:
    """Reclaim 20-bar VWAP with >=2.0x volume surge & bullish close."""
    if i < 25:
        return False
    vw = float(ind["vwap20"][i])
    pvw = float(ind["vwap20"][i - 1])
    avg_v = float(ind["vol_sma20"][i - 1])
    crossed = candles[i - 1].c <= pvw and candles[i].c > vw
    return crossed and avg_v > 0 and candles[i].v >= 2.0 * avg_v and _close_pos(candles[i]) >= 0.60


def strat_rsi_dip_in_uptrend(candles, ind, i) -> bool:
    """Fixed mean reversion: ONLY buy oversold RSI(14) turn-up inside confirmed uptrend (close > EMA50)."""
    if i < 55:
        return False
    r_prev = float(ind["rsi14"][i - 1])
    r_now = float(ind["rsi14"][i])
    above_trend = candles[i].c > float(ind["ema50"][i]) * 0.99 and float(ind["ema20"][i]) > float(ind["ema50"][i])
    return above_trend and r_prev < 38.0 and r_now > r_prev + 2.0 and candles[i].c > candles[i].o


def strat_atr_volatility_thrust(candles, ind, i) -> bool:
    """Momentum thrust: close jumps above EMA20 + 1.5*ATR14 with rising volume."""
    if i < 25:
        return False
    e20 = float(ind["ema20"][i])
    a14 = float(ind["atr14"][i])
    pe20 = float(ind["ema20"][i - 1])
    pa14 = float(ind["atr14"][i - 1])
    avg_v = float(ind["vol_sma20"][i - 1])
    prev_below = candles[i - 1].c <= pe20 + 1.5 * pa14
    now_above = candles[i].c > e20 + 1.5 * a14
    return prev_below and now_above and avg_v > 0 and candles[i].v >= 1.6 * avg_v and _close_pos(candles[i]) >= 0.65


def strat_supertrend_flip_3(candles, ind, i) -> bool:
    """Classic ATR Supertrend(10, 3.0) bearish->bullish flip on liquid pools."""
    if i < 25:
        return False
    return (not bool(ind["st_bull"][i - 1])) and bool(ind["st_bull"][i]) and _close_pos(candles[i]) >= 0.50


def strat_supertrend_flip_22(candles, ind, i) -> bool:
    """Faster ATR Supertrend(10, 2.2) bullish flip with EMA50 filter."""
    if i < 55:
        return False
    flipped = (not bool(ind["st_bull_tight"][i - 1])) and bool(ind["st_bull_tight"][i])
    return flipped and candles[i].c > float(ind["ema50"][i]) and _close_pos(candles[i]) >= 0.55


STRATEGIES: dict[str, tuple[StrategyFn, ExitConfig]] = {
    "mean_reversion_dip": (
        strat_mean_reversion_dip,
        ExitConfig(stop_loss_pct=0.22, partial_tp1_pct=0.40, breakeven_act_pct=0.22, trail_act_pct=0.28, trail_dist_pct=0.16, take_profit_pct=1.00, max_hold_bars=12),
    ),
    "bb_kc_squeeze": (
        strat_bb_kc_squeeze,
        ExitConfig(stop_loss_pct=0.14, partial_tp1_pct=0.28, breakeven_act_pct=0.16, trail_act_pct=0.22, trail_dist_pct=0.12, take_profit_pct=0.90, max_hold_bars=32),
    ),
    "donchian_20_vol": (
        strat_donchian_20_vol,
        ExitConfig(stop_loss_pct=0.12, partial_tp1_pct=0.25, breakeven_act_pct=0.15, trail_act_pct=0.20, trail_dist_pct=0.11, take_profit_pct=1.00, max_hold_bars=48),
    ),
    "donchian_48_swing": (
        strat_donchian_48_low_turn,
        ExitConfig(stop_loss_pct=0.14, partial_tp1_pct=0.35, breakeven_act_pct=0.20, trail_act_pct=0.25, trail_dist_pct=0.14, take_profit_pct=1.20, max_hold_bars=96),
    ),
    "ema_ribbon_pullback": (
        strat_ema_ribbon_pullback,
        ExitConfig(stop_loss_pct=0.10, partial_tp1_pct=0.22, breakeven_act_pct=0.14, trail_act_pct=0.18, trail_dist_pct=0.10, take_profit_pct=0.80, max_hold_bars=40),
    ),
    "vwap_vol_surge": (
        strat_vwap_volume_surge,
        ExitConfig(stop_loss_pct=0.12, partial_tp1_pct=0.25, breakeven_act_pct=0.15, trail_act_pct=0.20, trail_dist_pct=0.11, take_profit_pct=0.85, max_hold_bars=32),
    ),
    "rsi_dip_uptrend": (
        strat_rsi_dip_in_uptrend,
        ExitConfig(stop_loss_pct=0.10, partial_tp1_pct=0.22, breakeven_act_pct=0.14, trail_act_pct=0.18, trail_dist_pct=0.10, take_profit_pct=0.75, max_hold_bars=32),
    ),
    "atr_vol_thrust": (
        strat_atr_volatility_thrust,
        ExitConfig(stop_loss_pct=0.12, partial_tp1_pct=0.28, breakeven_act_pct=0.16, trail_act_pct=0.22, trail_dist_pct=0.12, take_profit_pct=1.00, max_hold_bars=40),
    ),
    "supertrend_10_3": (
        strat_supertrend_flip_3,
        ExitConfig(stop_loss_pct=0.15, partial_tp1_pct=0.35, breakeven_act_pct=0.20, trail_act_pct=0.25, trail_dist_pct=0.14, take_profit_pct=1.20, max_hold_bars=96),
    ),
    "supertrend_10_22_ema": (
        strat_supertrend_flip_22,
        ExitConfig(stop_loss_pct=0.12, partial_tp1_pct=0.30, breakeven_act_pct=0.18, trail_act_pct=0.22, trail_dist_pct=0.12, take_profit_pct=1.00, max_hold_bars=64),
    ),
}


# ---------------------------------------------------------------------------
# Realistic Portfolio Simulator (Conservative Intra-Bar Fill Order)
# ---------------------------------------------------------------------------

def simulate_pool(
    strategy_name: str,
    symbol: str,
    candles: list[Candle],
    ind: dict[str, list[float | bool]],
    fn: StrategyFn,
    ex: ExitConfig,
) -> list[TradeResult]:
    n = len(candles)
    split_idx = n // 2
    trades: list[TradeResult] = []
    pos_open = False
    entry_i = 0
    entry_px = 0.0
    notional = STARTING_BANKROLL * POSITION_PCT  # fixed $8 risk sizing for clean expectancy comparison
    qty_rem = 0.0
    peak_px = 0.0
    tp1_done = False
    be_locked = False
    realized_gross = 0.0
    fees_acc = 0.0
    cooldown_until = 0

    for i in range(60, n - 1):
        if pos_open:
            c = candles[i]
            held = i - entry_i
            stop_px = entry_px * (1.0 - ex.stop_loss_pct)
            if be_locked:
                stop_px = max(stop_px, entry_px * (1.0 + ex.breakeven_buf_pct))
            if peak_px >= entry_px * (1.0 + ex.trail_act_pct):
                stop_px = max(stop_px, peak_px * (1.0 - ex.trail_dist_pct))

            exit_px = 0.0
            exit_reason = ""
            # Conservative: check stop-loss FIRST if candle wick hits stop
            if c.l <= stop_px:
                exit_px = min(c.o, stop_px) * (1.0 - BASE_SLIPPAGE_PCT)
                exit_reason = "STOP_LOSS" if not be_locked and peak_px < entry_px * (1.0 + ex.trail_act_pct) else "TRAIL_OR_BE_STOP"
            else:
                # Update peak after surviving stop
                if c.h > peak_px:
                    peak_px = c.h
                if peak_px >= entry_px * (1.0 + ex.breakeven_act_pct):
                    be_locked = True
                # Partial TP1
                if (not tp1_done) and c.h >= entry_px * (1.0 + ex.partial_tp1_pct):
                    tp1_px = entry_px * (1.0 + ex.partial_tp1_pct) * (1.0 - BASE_SLIPPAGE_PCT)
                    sell_qty = qty_rem * ex.partial_tp1_frac
                    proceeds = sell_qty * tp1_px
                    fee = proceeds * SWAP_FEE_PCT + NET_FEE_USD
                    realized_gross += (tp1_px - entry_px) * sell_qty
                    fees_acc += fee
                    qty_rem -= sell_qty
                    tp1_done = True
                    be_locked = True
                # Full TP2
                if c.h >= entry_px * (1.0 + ex.take_profit_pct):
                    exit_px = entry_px * (1.0 + ex.take_profit_pct) * (1.0 - BASE_SLIPPAGE_PCT)
                    exit_reason = "TAKE_PROFIT_2"
                elif held >= ex.max_hold_bars:
                    exit_px = c.c * (1.0 - BASE_SLIPPAGE_PCT)
                    exit_reason = "TIME_STOP"

            if exit_reason:
                fee = qty_rem * exit_px * SWAP_FEE_PCT + NET_FEE_USD
                realized_gross += (exit_px - entry_px) * qty_rem
                fees_acc += fee
                net = realized_gross - fees_acc
                pnl_pct = (net / notional) * 100.0
                trades.append(
                    TradeResult(
                        strategy=strategy_name,
                        symbol=symbol,
                        entry_idx=entry_i,
                        exit_idx=i,
                        entry_ts=candles[entry_i].ts,
                        exit_ts=c.ts,
                        gross_pnl_usd=round(realized_gross, 4),
                        fees_usd=round(fees_acc, 4),
                        net_pnl_usd=round(net, 4),
                        pnl_pct=round(pnl_pct, 2),
                        reason=exit_reason,
                        split="IS" if entry_i < split_idx else "OOS",
                    )
                )
                pos_open = False
                cooldown_until = i + (ex.cooldown_bars if exit_reason == "STOP_LOSS" else 4)
            continue

        if i < cooldown_until:
            continue

        if fn(candles, ind, i):
            next_c = candles[i + 1]
            if next_c.o <= 0:
                continue
            entry_px = next_c.o * (1.0 + BASE_SLIPPAGE_PCT)
            entry_fee = notional * SWAP_FEE_PCT + NET_FEE_USD
            qty_rem = (notional - entry_fee) / entry_px
            entry_i = i + 1
            peak_px = entry_px
            tp1_done = False
            be_locked = False
            realized_gross = 0.0
            fees_acc = entry_fee
            pos_open = True

    return trades


def summarize(trades: list[TradeResult]) -> dict[str, float | int]:
    if not trades:
        return {
            "n": 0, "wr": 0.0, "net_usd": 0.0, "gross_usd": 0.0, "fees_usd": 0.0,
            "fee_drag_pct": 0.0, "pf": 0.0, "exp_usd": 0.0, "max_dd_pct": 0.0,
        }
    wins = [t.net_pnl_usd for t in trades if t.net_pnl_usd > 0]
    losses = [abs(t.net_pnl_usd) for t in trades if t.net_pnl_usd <= 0]
    gross_wins = sum(t.gross_pnl_usd for t in trades if t.gross_pnl_usd > 0)
    net = sum(t.net_pnl_usd for t in trades)
    gross = sum(t.gross_pnl_usd for t in trades)
    fees = sum(t.fees_usd for t in trades)
    pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else (99.0 if sum(wins) > 0 else 0.0)
    fee_drag = (fees / gross_wins * 100.0) if gross_wins > 0 else 999.0

    # Chronological equity curve for max drawdown
    eq = STARTING_BANKROLL
    peak = eq
    max_dd = 0.0
    for t in sorted(trades, key=lambda x: x.exit_ts):
        eq += t.net_pnl_usd
        peak = max(peak, eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    return {
        "n": len(trades),
        "wr": round(len(wins) / len(trades) * 100.0, 1),
        "net_usd": round(net, 2),
        "gross_usd": round(gross, 2),
        "fees_usd": round(fees, 2),
        "fee_drag_pct": round(fee_drag, 1),
        "pf": round(pf, 2),
        "exp_usd": round(net / len(trades), 4),
        "max_dd_pct": round(max_dd, 2),
    }


def run_lab(target_pools: int = 22, aggregate: int = 15, limit: int = 1000) -> dict:
    print(f"[Lab] Discovering up to {target_pools} liquid Solana pools (Raydium/Orca/Meteora, LP >= $50k)...")
    pools = discover_pools(target_count=target_pools)
    print(f"[Lab] Discovered {len(pools)} pools: {[p.symbol for p in pools]}")

    dataset: list[tuple[PoolMeta, list[Candle], dict[str, list[float | bool]]]] = []
    for idx, pm in enumerate(pools, 1):
        cache_file = CACHE_DIR / f"{pm.pair_address}_{aggregate}m.json"
        cached = cache_file.exists()
        candles = fetch_pool_ohlcv(pm.pair_address, aggregate=aggregate, limit=limit)
        if len(candles) >= 150:
            dataset.append((pm, candles, precompute(candles)))
            days = (candles[-1].ts - candles[0].ts) / 86400.0
            print(f"  [{idx:02d}/{len(pools)}] {pm.symbol:10s} ({pm.dex:7s}, LP=${pm.liquidity_usd:,.0f}) -> {len(candles)} candles ({days:.1f}d) {'[cache]' if cached else '[live]'}")
        else:
            print(f"  [{idx:02d}/{len(pools)}] {pm.symbol:10s} skipped (only {len(candles)} candles)")
        if not cached:
            time.sleep(2.4)  # Polite pacing to avoid GeckoTerminal 429

    print(f"\n[Lab] Running {len(STRATEGIES)} strategies across {len(dataset)} pools ({sum(len(c) for _, c, _ in dataset):,} real candles)...")
    rows = []
    for name, (fn, ex) in STRATEGIES.items():
        all_trades: list[TradeResult] = []
        for pm, candles, ind in dataset:
            all_trades.extend(simulate_pool(name, pm.symbol, candles, ind, fn, ex))
        full_s = summarize(all_trades)
        is_s = summarize([t for t in all_trades if t.split == "IS"])
        oos_s = summarize([t for t in all_trades if t.split == "OOS"])
        rows.append({
            "strategy": name,
            "full": full_s,
            "is": is_s,
            "oos": oos_s,
        })

    rows.sort(key=lambda r: (r["oos"]["pf"] >= 1.0 and r["full"]["exp_usd"] > 0, r["full"]["pf"], r["full"]["net_usd"]), reverse=True)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "timeframe_min": aggregate,
        "pool_count": len(dataset),
        "total_candles": sum(len(c) for _, c, _ in dataset),
        "pools": [pm.__dict__ for pm, _, _ in dataset],
        "results": rows,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))

    # Build Markdown report
    lines = [
        f"# MemeArena OHLCV Backtest Lab Report",
        f"- **Generated:** {payload['generated_at']}",
        f"- **Timeframe:** `{aggregate}m` | **Pools:** `{len(dataset)}` | **Candles:** `{payload['total_candles']:,}`",
        f"- **Cost Model:** `0.25%` swap/leg + `0.20%` slip/leg + `$0.01` net/leg (~`0.9%+` RT), `$8` fixed notional, conservative SL-first fills",
        "",
        "## Leaderboard (Full / In-Sample / Out-of-Sample)",
        "| Strategy | Trades | WR% | Net $ | PF | Exp $/tr | Max DD% | Fee Drag% | IS Net $ | OOS Net $ | OOS PF | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        f, is_s, oos_s = r["full"], r["is"], r["oos"]
        if f["n"] >= 15 and f["pf"] >= 1.30 and oos_s["pf"] >= 1.15 and f["exp_usd"] > 0:
            verdict = "PROMOTE"
        elif f["pf"] >= 1.05 and oos_s["pf"] >= 1.0:
            verdict = "CANDIDATE"
        else:
            verdict = "KILL"
        lines.append(
            f"| `{r['strategy']}` | {f['n']} | {f['wr']}% | ${f['net_usd']:+.2f} | {f['pf']:.2f} | "
            f"${f['exp_usd']:+.3f} | {f['max_dd_pct']:.2f}% | {f['fee_drag_pct']:.1f}% | "
            f"${is_s['net_usd']:+.2f} | ${oos_s['net_usd']:+.2f} | {oos_s['pf']:.2f} | **{verdict}** |"
        )
    report = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report)
    print("\n" + report)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", type=int, default=20)
    parser.add_argument("--timeframe", type=int, default=15)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    run_lab(target_pools=args.pools, aggregate=args.timeframe, limit=args.limit)
