from __future__ import annotations

import math
import time
from typing import Any

from src.market.live_data import LiveMarketClient
from src.models import StrategySignal
from src.security.sanitizer import sanitize_many
from src.strategies.ohlcv_cache import LOW_FEE_DEXES, SharedOhlcv1hClient, completed_1h_candles


def evaluate_bb_reclaim(
    candles: list[list[float]],
    period: int = 20,
    std_mult: float = 2.0,
) -> dict[str, Any]:
    """Evaluate 1h Bollinger Lower-Band Reclaim entry & Upper-Band full-swing exit."""
    if len(candles) < period + 2:
        return {"buy": False, "sell": False, "bb_lo": 0.0, "bb_up": 0.0, "close": 0.0}
    closes = [float(c[4]) for c in candles]
    opens = [float(c[1]) for c in candles]

    def _bands(idx: int) -> tuple[float, float, float]:
        win = closes[idx - period + 1 : idx + 1]
        mean = sum(win) / period
        var = sum((x - mean) ** 2 for x in win) / period
        sd = math.sqrt(max(var, 0.0))
        return mean - std_mult * sd, mean, mean + std_mult * sd

    prev_lo, _prev_mid, _prev_up = _bands(len(closes) - 2)
    curr_lo, curr_mid, curr_up = _bands(len(closes) - 1)
    prev_c = closes[-2]
    curr_c = closes[-1]
    curr_o = opens[-1]

    buy = (prev_c < prev_lo) and (curr_c > curr_lo) and (curr_c > curr_o)
    sell = curr_c >= curr_up
    band_width_pct = ((curr_up - curr_lo) / curr_mid * 100.0) if curr_mid > 0 else 0.0
    return {
        "buy": bool(buy),
        "sell": bool(sell),
        "bb_lo": curr_lo,
        "bb_mid": curr_mid,
        "bb_up": curr_up,
        "close": curr_c,
        "band_width_pct": round(band_width_pct, 2),
    }


class BbReclaimStrategy:
    """Validated Strategy #2 (Lab v3 survivor, 48.4% WR, OOS=+$4.19 PF=3.43, No-SOLC OOS=+$3.18):

    1h Bollinger Lower-Band Reclaim (green close back inside band) -> Hold to Upper Band.
    Shares cached 1h OHLCV feed with RsiSwingStrategy so total API usage stays minimal.
    """

    NAME = "bb_reclaim"

    def __init__(self, market: LiveMarketClient, ohlcv: SharedOhlcv1hClient) -> None:
        self.market = market
        self.ohlcv = ohlcv
        self.health: dict[str, dict[str, Any]] = {
            "bb_reclaim_scan": {"status": "idle", "last_ok": 0.0, "error": "", "items": 0},
        }

    async def close(self) -> None:
        pass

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

            ev = evaluate_bb_reclaim(completed_1h_candles(candles, now))
            if ev["sell"] and not scan_res.is_blocked:
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="SELL",
                        confidence=0.82,
                        source="ohlcv_1h_bb_reclaim",
                        reason=f"BB upper-band exit | width={ev['band_width_pct']:.1f}%",
                        market=mkt,
                        timestamp=now,
                        metadata={"band_width_pct": ev["band_width_pct"]},
                    )
                )
            elif scan_res.is_blocked or (
                ev["buy"] and mkt.volume_1h_usd >= 12_000.0 and mkt.volume_5m_usd >= 500.0
            ):
                # Require meaningful band width (>4%) so the swing easily clears ~1% DEX RT fees
                if not scan_res.is_blocked and ev["band_width_pct"] < 4.0:
                    continue
                bw_score = min(1.0, ev["band_width_pct"] / 18.0)
                liq_score = min(1.0, mkt.liquidity_usd / 500_000.0)
                conf = round(max(0.45, min(0.95, 0.65 * bw_score + 0.35 * liq_score)), 3)
                signals.append(
                    StrategySignal(
                        strategy=self.NAME,
                        mint=mint,
                        symbol=mkt.symbol,
                        name=mkt.name,
                        side="BUY",
                        confidence=conf,
                        source="ohlcv_1h_bb_reclaim",
                        reason=(
                            f"1h BB lower reclaim | width={ev['band_width_pct']:.1f}% | "
                            f"LP=${mkt.liquidity_usd:,.0f}"
                        ),
                        market=mkt,
                        timestamp=now,
                        metadata={
                            "band_width_pct": ev["band_width_pct"],
                            "injection_score": scan_res.injection_score,
                        },
                    )
                )

        self.health["bb_reclaim_scan"]["status"] = "ok"
        self.health["bb_reclaim_scan"]["last_ok"] = now
        self.health["bb_reclaim_scan"]["items"] = evaluated
        return signals, injection_alerts
