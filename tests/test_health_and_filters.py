from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

from src.models import TokenMarketData
from src.strategies.smart_money import SmartMoneyStrategy
from src.tools.health_check import analyze


def test_smart_money_filters_cross_batch_arb_flip(tmp_path: Path) -> None:
    market = AsyncMock()
    market.fetch_token_boosts.return_value = []
    market.fetch_token_profiles.return_value = []
    market.fetch_tokens_market_data.return_value = {
        "MINT_FLIP": TokenMarketData(mint="MINT_FLIP", symbol="FLIP", name="FlipToken", liquidity_usd=100_000.0)
    }

    strat = SmartMoneyStrategy(market=market, wallets_path=tmp_path / "wallets.json", helius_api_key="test")
    strat.save_wallets([{"address": "WALLET_A", "label": "Bot", "weight": 1.0, "enabled": True}])

    now = time.time()
    # Batch 1: BUY
    strat._poll_wallet_helius = AsyncMock(
        return_value=[
            {
                "wallet": "WALLET_A",
                "label": "Bot",
                "mint": "MINT_FLIP",
                "side": "BUY",
                "amount": 100.0,
                "signature": "sig1",
                "source": "helius_swap",
                "timestamp": now - 113.0,
            }
        ]
    )
    sigs1, _ = asyncio.run(strat.scan())
    assert any(s.mint == "MINT_FLIP" and s.side == "BUY" for s in sigs1)

    # Batch 2: SELL 113s later -> must be filtered out as cross-cycle arb flip!
    strat._poll_wallet_helius = AsyncMock(
        return_value=[
            {
                "wallet": "WALLET_A",
                "label": "Bot",
                "mint": "MINT_FLIP",
                "side": "SELL",
                "amount": 100.0,
                "signature": "sig2",
                "source": "helius_swap",
                "timestamp": now,
            }
        ]
    )
    sigs2, evts2 = asyncio.run(strat.scan())
    assert not any(s.mint == "MINT_FLIP" for s in sigs2)
    assert not any(e["mint"] == "MINT_FLIP" for e in evts2)
    asyncio.run(strat.close())


def test_health_check_detects_ok_and_starvation() -> None:
    now = time.time()
    base_state = {
        "engine": {
            "running": True,
            "global_kill_switch": False,
            "cycle_count": 40,
            "last_cycle_ts": now - 10,
            "last_cycle_duration_ms": 900,
            "poll_interval_seconds": 35,
            "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 60.5, "sol_1h_pct": 0.2, "sol_5m_pct": 0.1},
            "last_error": "",
        },
        "feeds": {
            name: {"status": "ok", "last_ok": now - 5, "error": ""}
            for name in ("dexscreener", "rugcheck", "geckoterminal", "mean_reversion_scan", "helius")
        },
        "strategies": {
            "mean_reversion": {
                "equity_usd": 100.0,
                "total_pnl_pct": 0.0,
                "total_pnl_usd": 0.0,
                "closed_trades": 0,
                "open_positions_count": 0,
                "blocked_count": 2,
                "total_fees_usd": 0.0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "expectancy_usd": 0.0,
                "max_drawdown_pct": 0.0,
                "consecutive_losses": 0,
                "paused": False,
            }
        },
        "positions": [],
        "trades": [],
        "blocked_events": [],
        "injection_alerts": [],
        "wallets": [],
        "recent_wallet_events": [],
    }
    report = analyze({"status": "ok", "running": True, "cycle_count": 40}, base_state, None, "http://test")
    assert report["overall"] == "WARN"
    assert any("0 trades & 0 open positions" in f["title"] for f in report["findings"])

    # Healthy active case
    base_state["strategies"]["mean_reversion"]["open_positions_count"] = 1
    report_ok = analyze({"status": "ok", "running": True, "cycle_count": 40}, base_state, None, "http://test")
    assert report_ok["overall"] == "OK"
    assert report_ok["findings"] == []
