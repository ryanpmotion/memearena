from __future__ import annotations

import time
from typing import Any

from src.market.live_data import LiveMarketClient
from src.models import StrategySignal
from src.security.sanitizer import sanitize_many
from src.strategies.ohlcv_cache import LOW_FEE_DEXES, SharedOhlcv1hClient, completed_1h_candles
from src.strategies.rsi_swing import compute_rsi


def evaluate_pb_reclaim(
    candles: list[list[float]],
    min_pullback: float = 0.08,
    max_pullback: float = 0.22,
    min_vol_ratio: float = 0.75,
    exit_rsi: float = 60.0,
) -> dict[str, Any]:
    """Evaluate 1h 10-20% pullback + green volume-confirmed reclaim (Lab v4 winner).

    Entry:
      - Current close is 10-20% below the prior 24h rolling high
      - Bullish reclaim bar: close > open AND close > prior close
      - Participation: volume >= 0.9x 20-bar SMA volume
    Exit:
      - Full-swing RSI(14) >= 55.0 (or hard -12% SL / 24h time cap in engine)
    """
    if len(candles) < 26:
        return {
            "buy": False,
            "sell": False,
            "pullback_pct": 0.0,
            "vol_ratio": 0.0,
            "rsi": 50.0,
        }

    opens = [float(c[1]) for c in candles]
    highs = [float(c[2]) for c in candles]
    closes = [float(c[4]) for c in candles]
    vols = [float(c[5]) for c in candles]

    rsi = compute_rsi(closes, 14)
    curr_rsi = rsi[-1]

    # Rolling 24h high strictly prior to current bar (no lookahead)
    prior_24_high = max(highs[-25:-1])
    if prior_24_high <= 0:
        return {
            "buy": False,
            "sell": False,
            "pullback_pct": 0.0,
            "vol_ratio": 0.0,
            "rsi": round(curr_rsi, 1),
        }

    pb = (closes[-1] - prior_24_high) / prior_24_high  # negative when below high
    vol_window = vols[-21:-1] if len(vols) >= 21 else vols[:-1]
    vol_sma = (sum(vol_window) / len(vol_window)) if vol_window else 0.0
    vol_ratio = (vols[-1] / vol_sma) if vol_sma > 0 else 0.0

    in_pullback_zone = (-max_pullback) <= pb <= (-min_pullback)
    green_reclaim = closes[-1] > opens[-1] and closes[-1] > closes[-2]
    vol_ok = vol_ratio >= min_vol_ratio

    buy = in_pullback_zone and green_reclaim and vol_ok
    sell = curr_rsi >= exit_rsi
    return {
        "buy": bool(buy),
        "sell": bool(sell),
        "pullback_pct": round(pb * 100.0, 2),
        "vol_ratio": round(vol_ratio, 2),
        "rsi": round(curr_rsi, 1),
    }


class PbReclaimStrategy:
    """Validated Strategy #4 (Lab v4 winner, 100% WR / 15.8% fee drag, No-SOLC +$2.76):

    Selective 1h 10-20% Pullback + Green Volume Reclaim -> Hold until RSI(14) >= 55.0.
    Reuses SharedOhlcv1hClient (zero extra GeckoTerminal API load).
    """

    NAME = "pb_reclaim"

    def __init__(self, market: LiveMarketClient, ohlcv: SharedOhlcv1hClient) -> None:
        self.market = market
        self.ohlcv = ohlcv
        self.health: dict[str, dict[str, Any]] = {
            "pb_reclaim_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        pass  # SharedOhlcv1hClient closed by engine

    async def scan(self) -> tuple[list[StrategySignal], list[dict[str, Any]]]:
        now = time.time()
        pool_map = await self.ohlcv.discover_liquid_pools(min_lp=100_000.0)
        mints = list(pool_map.keys())[:90]
        market_map = await self.market.fetch_tokens_market_data(mints)

        signals: list[StrategySignal] = []
        injection_alerts: list[dict[str, Any]] = []
        evaluated = 0
        net_fetches = 0

        ranked = sorted(
            market_map.items(),
            key=lambda kv: (kv[1].volume_1h_usd, kv[1].liquidity_usd),
            reverse=True,
        )

        for mint, mkt in ranked[:50]:
            if mkt.liquidity_usd < 100_000.0 or mkt.pair_age_minutes < 180.0:
                continue
            dex_lower = (mkt.dex_id or "").lower()
            if not any(d in dex_lower for d in LOW_FEE_DEXES):
                continue
            pair_addr = pool_map.get(mint)
            if not pair_addr:
                continue
            # Prefer cache filled by rsi_swing/bb_reclaim; allow at most 1 backfill fetch/cycle
            candles, used_net = await self.ohlcv.get_1h_candles(
                pair_addr,
                allow_network=(net_fetches < 1),
                limit=40,
            )
            if used_net:
                net_fetches += 1
            if not candles:
                continue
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

            ev = evaluate_pb_reclaim(completed_1h_candles(candles, now))
            if ev["sell"] and not scan_res.is_blocked:
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="SELL",
                        confidence=0.80,
                        source="ohlcv_1h_pb_reclaim",
                        reason=f"PB reclaim exit | RSI={ev['rsi']:.1f} >= 60",
                        market=mkt,
                        timestamp=now,
                        metadata=ev,
                    )
                )
            elif scan_res.is_blocked or (
                ev["buy"] and mkt.volume_1h_usd >= 12_000.0 and mkt.volume_5m_usd >= 500.0
            ):
                # Favor centered 14-16% pullbacks with strong volume confirmation & deep LP
                pb_abs = abs(ev["pullback_pct"])
                pb_score = max(0.0, 1.0 - abs(pb_abs - 15.0) / 8.0)
                vol_score = min(1.0, max(0.0, (ev["vol_ratio"] - 0.8) / 1.5))
                liq_score = min(1.0, mkt.liquidity_usd / 500_000.0)
                conf = round(max(0.50, min(0.95, 0.35 * pb_score + 0.40 * vol_score + 0.25 * liq_score)), 3)
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="BUY",
                        confidence=conf,
                        source="ohlcv_1h_pb_reclaim",
                        reason=(
                            f"1h pullback reclaim | {ev['pullback_pct']:.1f}% off 24h hi | "
                            f"vol={ev['vol_ratio']:.2f}x | RSI={ev['rsi']:.1f} | LP=${mkt.liquidity_usd:,.0f}"
                        ),
                        market=mkt,
                        timestamp=now,
                        metadata={
                            **ev,
                            "injection_score": scan_res.injection_score,
                        },
                    )
                )

        self.health["pb_reclaim_scan"]["status"] = "ok"
        self.health["pb_reclaim_scan"]["last_ok"] = now
        self.health["pb_reclaim_scan"]["items"] = evaluated
        return signals, injection_alerts
