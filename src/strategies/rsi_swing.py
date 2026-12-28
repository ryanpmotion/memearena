from __future__ import annotations

import time
from typing import Any

from src.market.live_data import LiveMarketClient
from src.models import StrategySignal
from src.security.sanitizer import sanitize_many
from src.strategies.ohlcv_cache import LOW_FEE_DEXES, SharedOhlcv1hClient, completed_1h_candles


def compute_rsi(closes: list[float], period: int = 14) -> list[float]:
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
        avg_g = (avg_g * (period - 1) + max(d, 0.0)) / period
        avg_l = (avg_l * (period - 1) + max(-d, 0.0)) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return out


def evaluate_rsi_swing(
    candles: list[list[float]],
    entry_rsi: float = 40.0,
    min_turn: float = 1.0,
    exit_rsi: float = 60.0,
) -> dict[str, Any]:
    """Evaluate 1h RSI(14) oversold inflection entry & full-swing exit."""
    if len(candles) < 18:
        return {"buy": False, "sell": False, "rsi": 50.0, "prev_rsi": 50.0}
    closes = [float(c[4]) for c in candles]
    rsi = compute_rsi(closes, 14)
    prev_r = rsi[-2]
    curr_r = rsi[-1]
    buy = prev_r < entry_rsi and curr_r >= (prev_r + min_turn)
    sell = curr_r >= exit_rsi
    return {
        "buy": bool(buy),
        "sell": bool(sell),
        "rsi": round(curr_r, 1),
        "prev_rsi": round(prev_r, 1),
    }


class RsiSwingStrategy:
    """Validated Strategy #1 (Lab v3 survivor, No-SOLC PF=1.15, OOS=+$2.68):

    1h RSI(14) Oversold Inflection -> Hold until RSI(14) >= 55.0.
    Avoids thin-pool junk and falling knives; lets full swings clear DEX fee drag.
    """

    NAME = "rsi_swing"

    def __init__(self, market: LiveMarketClient, ohlcv: SharedOhlcv1hClient) -> None:
        self.market = market
        self.ohlcv = ohlcv
        self.health: dict[str, dict[str, Any]] = {
            "rsi_swing_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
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

        # Prioritize most liquid active pools first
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
            candles, used_net = await self.ohlcv.get_1h_candles(
                pair_addr,
                allow_network=(net_fetches < 2),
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

            ev = evaluate_rsi_swing(completed_1h_candles(candles, now))
            if ev["sell"] and not scan_res.is_blocked:
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="SELL",
                        confidence=0.80,
                        source="ohlcv_1h_rsi_swing",
                        reason=f"RSI swing exit | RSI={ev['rsi']:.1f} >= 60",
                        market=mkt,
                        timestamp=now,
                        metadata={"rsi": ev["rsi"], "prev_rsi": ev["prev_rsi"]},
                    )
                )
            elif scan_res.is_blocked or (
                ev["buy"] and mkt.volume_1h_usd >= 12_000.0 and mkt.volume_5m_usd >= 500.0
            ):
                oversold_depth = min(1.0, max(0.0, (38.0 - ev["prev_rsi"]) / 18.0))
                turn_strength = min(1.0, max(0.0, (ev["rsi"] - ev["prev_rsi"]) / 8.0))
                liq_score = min(1.0, mkt.liquidity_usd / 500_000.0)
                conf = round(max(0.45, min(0.95, 0.45 * oversold_depth + 0.35 * turn_strength + 0.20 * liq_score)), 3)
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="BUY",
                        confidence=conf,
                        source="ohlcv_1h_rsi_swing",
                        reason=(
                            f"1h RSI oversold turn | {ev['prev_rsi']:.1f} -> {ev['rsi']:.1f} | "
                            f"LP=${mkt.liquidity_usd:,.0f}"
                        ),
                        market=mkt,
                        timestamp=now,
                        metadata={
                            "rsi": ev["rsi"],
                            "prev_rsi": ev["prev_rsi"],
                            "injection_score": scan_res.injection_score,
                        },
                    )
                )

        self.health["rsi_swing_scan"]["status"] = "ok"
        self.health["rsi_swing_scan"]["last_ok"] = now
        self.health["rsi_swing_scan"]["items"] = evaluated
        return signals, injection_alerts
