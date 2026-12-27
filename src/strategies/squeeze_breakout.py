from __future__ import annotations

import math
import time
from typing import Any

import httpx

from src.market.live_data import LiveMarketClient, USER_AGENT
from src.models import StrategySignal
from src.security.sanitizer import sanitize_many

LOW_FEE_DEXES = ("raydium", "orca", "meteora")


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def detect_bb_kc_squeeze(
    candles: list[list[float]],
    bb_period: int = 20,
    bb_std_mult: float = 2.0,
    kc_period: int = 20,
    kc_atr_mult: float = 1.5,
    vol_mult: float = 1.5,
) -> dict[str, Any]:
    """Detect Bollinger-inside-Keltner Volatility Squeeze + Volume Expansion breakout.

    Expects GeckoTerminal OHLCV rows: [ts, open, high, low, close, volume] ordered oldest->newest.
    Returns dict with `signal` bool and computed diagnostics.
    """
    if len(candles) < max(bb_period, kc_period) + 2:
        return {"signal": False, "reason": "insufficient_candles", "count": len(candles)}

    highs = [float(c[2]) for c in candles]
    lows = [float(c[3]) for c in candles]
    closes = [float(c[4]) for c in candles]
    vols = [float(c[5]) for c in candles]

    # True Range series
    trs: list[float] = []
    for i in range(len(candles)):
        if i == 0:
            trs.append(max(0.0, highs[i] - lows[i]))
        else:
            trs.append(
                max(
                    highs[i] - lows[i],
                    abs(highs[i] - closes[i - 1]),
                    abs(lows[i] - closes[i - 1]),
                )
            )

    ema_mid = _ema(closes, kc_period)
    squeeze_flags: list[bool] = []
    bb_uppers: list[float] = []
    bb_widths: list[float] = []

    for i in range(len(candles)):
        if i < bb_period - 1:
            squeeze_flags.append(False)
            bb_uppers.append(closes[i])
            bb_widths.append(0.0)
            continue
        win = closes[i - bb_period + 1 : i + 1]
        mean = sum(win) / bb_period
        var = sum((x - mean) ** 2 for x in win) / bb_period
        std = math.sqrt(max(var, 0.0))
        bb_up = mean + bb_std_mult * std
        bb_lo = mean - bb_std_mult * std
        bb_uppers.append(bb_up)
        bb_widths.append((bb_up - bb_lo) / mean if mean > 0 else 0.0)

        atr_win = trs[max(0, i - kc_period + 1) : i + 1]
        atr = sum(atr_win) / len(atr_win)
        kc_up = ema_mid[i] + kc_atr_mult * atr
        kc_lo = ema_mid[i] - kc_atr_mult * atr
        squeeze_flags.append(bb_up < kc_up and bb_lo > kc_lo)

    # Was the asset compressed (BB inside KC) in any of the prior 5 bars?
    prior_squeeze_bars = sum(1 for f in squeeze_flags[-6:-1] if f)
    was_squeezed = prior_squeeze_bars >= 1

    last_close = closes[-1]
    prev_bb_upper = bb_uppers[-2]
    breakout = last_close > prev_bb_upper if prev_bb_upper > 0 else False

    vol_window = vols[-bb_period - 1 : -1]
    avg_vol = (sum(vol_window) / len(vol_window)) if vol_window else 0.0
    vol_ratio = (vols[-1] / avg_vol) if avg_vol > 0 else 0.0
    vol_expanded = avg_vol > 0 and vol_ratio >= vol_mult

    # Also ensure candle actually closed near its high (not a rejected upper wick fakeout)
    candle_range = highs[-1] - lows[-1]
    close_pos = ((last_close - lows[-1]) / candle_range) if candle_range > 0 else 0.5
    strong_close = close_pos >= 0.55

    signal = bool(was_squeezed and breakout and vol_expanded and strong_close)
    return {
        "signal": signal,
        "was_squeezed": was_squeezed,
        "squeeze_bars": prior_squeeze_bars,
        "breakout": breakout,
        "vol_ratio": round(vol_ratio, 2),
        "close_pos": round(close_pos, 2),
        "bb_width_pct": round(bb_widths[-2] * 100.0, 2),
        "last_close": last_close,
        "prev_bb_upper": prev_bb_upper,
    }


class SqueezeBreakoutStrategy:
    """Strategy 3: Volatility Squeeze + Volume-Expansion Breakout.

    Genuinely uncorrelated with Mean-Reversion (buys dips) and Smart-Money (copies wallets):
      - Targets established liquid Solana pools (Raydium/Orca/Meteora, LP >= $75k, age >= 60m).
      - Uses free DexScreener search for discovery (zero GeckoTerminal trending load).
      - Fetches real 5m OHLCV candles from GeckoTerminal (10m cache per pool, max 2 uncached/cycle).
      - Fires only when BB contracts inside KC (coiled spring), then price closes above BB_upper
        with >= 1.5x volume expansion and healthy anti-fakeout buy flow.
    """

    NAME = "squeeze_breakout"

    def __init__(self, market: LiveMarketClient) -> None:
        self.market = market
        self._client = httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json;version=20230203"},
            follow_redirects=True,
        )
        # Cache OHLCV per pool_address for 10 min + backoff on 429 rate limits
        self._ohlcv_cache: dict[str, tuple[float, list[list[float]]]] = {}
        self._ohlcv_backoff_until: float = 0.0
        self.health: dict[str, dict[str, Any]] = {
            "squeeze_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def _discover_liquid_pools(self) -> dict[str, str]:
        """Return mapping mint -> best low-fee pool_address using free DexScreener search."""
        pool_map: dict[str, str] = {}
        best_liq: dict[str, float] = {}
        for q in ("raydium", "orca", "meteora", "BONK", "WIF", "SOL"):
            try:
                r = await self._client.get(
                    "https://api.dexscreener.com/latest/dex/search",
                    params={"q": q},
                )
                if r.status_code != 200:
                    continue
                for p in (r.json().get("pairs") or []):
                    if str(p.get("chainId", "")).lower() != "solana":
                        continue
                    dex = str(p.get("dexId") or "").lower()
                    if not any(d in dex for d in LOW_FEE_DEXES):
                        continue
                    liq = float((p.get("liquidity") or {}).get("usd") or 0.0)
                    if liq < 75_000.0:
                        continue
                    mint = str((p.get("baseToken") or {}).get("address") or "").strip()
                    pair_addr = str(p.get("pairAddress") or "").strip()
                    if len(mint) >= 32 and len(pair_addr) >= 32 and liq > best_liq.get(mint, 0.0):
                        best_liq[mint] = liq
                        pool_map[mint] = pair_addr
            except Exception:
                continue
        return pool_map

    async def _fetch_5m_ohlcv(self, pair_address: str, cache_ttl: float = 600.0) -> tuple[list[list[float]], bool]:
        """Return (candles oldest->newest, used_network)."""
        now = time.time()
        cached = self._ohlcv_cache.get(pair_address)
        if cached and (now - cached[0]) < cache_ttl:
            return cached[1], False
        if now < self._ohlcv_backoff_until:
            return (cached[1] if cached else []), False
        try:
            r = await self._client.get(
                f"https://api.geckoterminal.com/api/v2/networks/solana/pools/{pair_address}/ohlcv/minute",
                params={"aggregate": 5, "limit": 30},
            )
            if r.status_code != 200:
                if r.status_code == 429:
                    retry_after = r.headers.get("Retry-After")
                    try:
                        cooldown = max(120.0, float(retry_after)) if retry_after else 180.0
                    except ValueError:
                        cooldown = 180.0
                    self._ohlcv_backoff_until = now + cooldown
                    self.health["squeeze_scan"]["error"] = f"GeckoTerminal OHLCV 429 (backing off {int(cooldown)}s)"
                return (cached[1] if cached else []), True
            rows = (
                ((r.json().get("data") or {}).get("attributes") or {}).get("ohlcv_list") or []
            )
            # GeckoTerminal returns newest -> oldest; reverse to oldest -> newest
            candles = list(reversed(rows))
            if candles:
                self._ohlcv_cache[pair_address] = (now, candles)
            self._ohlcv_backoff_until = 0.0
            return candles, True
        except Exception:
            return (cached[1] if cached else []), True

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        now = time.time()
        pool_map = await self._discover_liquid_pools()
        mints = list(pool_map.keys())[:45]
        market_map = await self.market.fetch_tokens_market_data(mints)

        signals: list[StrategySignal] = []
        injection_alerts: list[dict[str, Any]] = []
        evaluated = 0
        network_fetches = 0
        max_network_fetches_per_cycle = 2

        # Prioritize active, non-parabolic liquid candidates for OHLCV squeeze checks
        candidates = []
        for mint, mkt in market_map.items():
            if mkt.pair_age_minutes < 60.0 or mkt.liquidity_usd < 75_000.0:
                continue
            if mkt.volume_1h_usd < 15_000.0 or mkt.volume_5m_usd < 2_500.0:
                continue
            dex_lower = (mkt.dex_id or "").lower()
            if not any(d in dex_lower for d in LOW_FEE_DEXES):
                continue
            bs_5m = mkt.buys_5m / max(mkt.sells_5m, 1)
            # Pre-filter healthy momentum breakout window (not falling, not vertical blow-off, no wash spikes)
            if not (0.5 <= mkt.price_change_5m_pct <= 12.0):
                continue
            if not (mkt.buys_5m >= 8 and 1.15 <= bs_5m <= 6.0):
                continue
            candidates.append((mkt.volume_5m_usd, mint, mkt, bs_5m))

        candidates.sort(key=lambda x: x[0], reverse=True)

        for _vol5, mint, mkt, bs_5m in candidates[:8]:
            evaluated += 1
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
            pair_addr = pool_map.get(mint)
            if not pair_addr:
                continue
            is_cached = pair_addr in self._ohlcv_cache and (now - self._ohlcv_cache[pair_addr][0]) < 600.0
            if not is_cached and network_fetches >= max_network_fetches_per_cycle:
                continue
            candles, used_net = await self._fetch_5m_ohlcv(pair_addr)
            if used_net:
                network_fetches += 1

            sqz = detect_bb_kc_squeeze(candles)
            if not scan_res.is_blocked and not sqz.get("signal"):
                continue

            vol_score = min(1.0, float(sqz.get("vol_ratio", 0.0)) / 3.0)
            sqz_score = min(1.0, float(sqz.get("squeeze_bars", 0)) / 4.0)
            flow_score = min(1.0, (min(bs_5m, 4.0) - 1.0) / 2.0)
            liq_score = min(1.0, mkt.liquidity_usd / 250_000.0)
            conf = round(
                max(
                    0.0,
                    min(
                        0.95,
                        0.30 * vol_score + 0.25 * sqz_score + 0.25 * flow_score + 0.20 * liq_score,
                    ),
                ),
                3,
            )

            signals.append(
                StrategySignal(
                    strategy=self.NAME,
                    mint=mint,
                    symbol=mkt.symbol,
                    name=mkt.name,
                    side="BUY",
                    confidence=conf,
                    source="bb_kc_squeeze_breakout",
                    reason=(
                        f"Squeeze breakout | sqzBars={sqz.get('squeeze_bars', 0)} | "
                        f"vol={sqz.get('vol_ratio', 0)}x | 5m={mkt.price_change_5m_pct:+.1f}% | "
                        f"B/S={bs_5m:.2f} | LP=${mkt.liquidity_usd:,.0f}"
                    ),
                    market=mkt,
                    timestamp=now,
                    metadata={
                        "squeeze_bars": sqz.get("squeeze_bars", 0),
                        "vol_ratio": sqz.get("vol_ratio", 0.0),
                        "close_pos": sqz.get("close_pos", 0.0),
                        "bb_width_pct": sqz.get("bb_width_pct", 0.0),
                        "injection_score": scan_res.injection_score,
                    },
                )
            )

        # Prune stale OHLCV cache entries (> 1h)
        if len(self._ohlcv_cache) > 80:
            self._ohlcv_cache = {k: v for k, v in self._ohlcv_cache.items() if (now - v[0]) <= 3600.0}

        self.health["squeeze_scan"]["status"] = "ok"
        self.health["squeeze_scan"]["last_ok"] = now
        self.health["squeeze_scan"]["items"] = evaluated
        if network_fetches == 0 or not self.health["squeeze_scan"]["error"]:
            self.health["squeeze_scan"]["error"] = ""

        signals.sort(key=lambda s: s.confidence, reverse=True)
        return signals[:6], injection_alerts
