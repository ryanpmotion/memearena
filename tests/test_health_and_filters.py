from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

from src.models import TokenMarketData
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.smart_money import SmartMoneyStrategy
from src.strategies.squeeze_breakout import detect_bb_kc_squeeze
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
            for name in ("dexscreener", "rugcheck", "geckoterminal_1h", "rsi_swing_scan", "bb_reclaim_scan", "pb_reclaim_scan", "helius")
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


def test_smart_money_skips_dust_buy_transfer(tmp_path: Path) -> None:
    market = AsyncMock()
    market.fetch_token_boosts.return_value = []
    market.fetch_token_profiles.return_value = []
    market.fetch_tokens_market_data.return_value = {
        "MINT_DUST": TokenMarketData(mint="MINT_DUST", symbol="MET", name="Meteora", price_usd=1.0, liquidity_usd=100_000.0),
        "MINT_REAL": TokenMarketData(mint="MINT_REAL", symbol="REAL", name="RealCoin", price_usd=1.0, liquidity_usd=100_000.0),
    }

    strat = SmartMoneyStrategy(market=market, wallets_path=tmp_path / "wallets.json", helius_api_key="test")
    strat.save_wallets([{"address": "WALLET_A", "label": "Acc", "weight": 1.0, "enabled": True}])
    now = time.time()
    strat._poll_wallet_helius = AsyncMock(
        return_value=[
            {"wallet": "WALLET_A", "label": "Acc", "mint": "MINT_DUST", "side": "BUY", "amount": 0.68, "signature": "s1", "source": "helius_swap", "timestamp": now},
            {"wallet": "WALLET_A", "label": "Acc", "mint": "MINT_REAL", "side": "BUY", "amount": 40.0, "signature": "s2", "source": "helius_swap", "timestamp": now},
        ]
    )
    sigs, _ = asyncio.run(strat.scan())
    buy_mints = {s.mint for s in sigs if s.side == "BUY"}
    assert "MINT_DUST" not in buy_mints
    assert "MINT_REAL" in buy_mints
    asyncio.run(strat.close())


def test_mean_reversion_blocks_spike_and_requires_two_cycles() -> None:
    async def _run() -> None:
        market = AsyncMock()
        mr = MeanReversionStrategy(market=market)
        mr._fetch_geckoterminal_mints = AsyncMock(return_value=["MINT_HEDWIG", "MINT_BONK"])
        empty_resp = AsyncMock()
        empty_resp.status_code = 200
        empty_resp.json = lambda: {"pairs": []}
        mr._client.get = AsyncMock(return_value=empty_resp)

        hedwig = TokenMarketData(
            mint="MINT_HEDWIG",
            symbol="Hedwig",
            name="Hedwig",
            dex_id="raydium",
            price_usd=0.01,
            liquidity_usd=61_746.0,
            volume_5m_usd=18_000.0,
            volume_1h_usd=220_000.0,
            pair_age_minutes=120.0,
            price_change_1h_pct=-21.2,
            price_change_5m_pct=9.6,
            buys_5m=27,
            sells_5m=1,
        )
        bonk = TokenMarketData(
            mint="MINT_BONK",
            symbol="Bonk",
            name="Bonk",
            dex_id="orca",
            price_usd=0.000002,
            liquidity_usd=217_648.0,
            volume_5m_usd=14_500.0,
            volume_1h_usd=180_000.0,
            pair_age_minutes=500.0,
            price_change_1h_pct=-10.1,
            price_change_5m_pct=0.2,
            buys_5m=29,
            sells_5m=20,
        )
        market.fetch_tokens_market_data.return_value = {"MINT_HEDWIG": hedwig, "MINT_BONK": bonk}

        # Cycle 1: Hedwig rejected (spike +9.6% & B/S=27); Bonk waits for 2nd confirmation cycle
        sigs1, _ = await mr.scan()
        assert sigs1 == []

        # Cycle 2: Bonk confirmed; Hedwig still blocked
        sigs2, _ = await mr.scan()
        assert [s.symbol for s in sigs2] == ["Bonk"]
        await mr.close()

    asyncio.run(_run())


def test_health_check_parses_sell_reason_gap_down() -> None:
    now = time.time()
    state = {
        "engine": {
            "running": True,
            "global_kill_switch": False,
            "cycle_count": 50,
            "last_cycle_ts": now - 5,
            "last_cycle_duration_ms": 900,
            "poll_interval_seconds": 35,
            "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 61.0, "sol_1h_pct": 0.5, "sol_5m_pct": 0.1},
            "last_error": "",
        },
        "feeds": {
            name: {"status": "ok", "last_ok": now - 5, "error": ""}
            for name in ("dexscreener", "rugcheck", "geckoterminal_1h", "rsi_swing_scan", "bb_reclaim_scan", "pb_reclaim_scan", "helius")
        },
        "strategies": {
            "mean_reversion": {
                "equity_usd": 97.8,
                "total_pnl_pct": -2.2,
                "total_pnl_usd": -2.2,
                "closed_trades": 1,
                "open_positions_count": 1,
                "blocked_count": 2,
                "total_fees_usd": 0.08,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "expectancy_usd": -2.2,
                "max_drawdown_pct": 2.2,
                "consecutive_losses": 1,
                "paused": False,
            }
        },
        "positions": [],
        "trades": [
            {"strategy": "mean_reversion", "side": "SELL", "symbol": "Hedwig", "reason": "STOP_LOSS (-28.3%)", "fee_usd": 0.023}
        ],
        "blocked_events": [],
        "injection_alerts": [],
        "wallets": [],
        "recent_wallet_events": [],
    }
    report = analyze({"status": "ok", "running": True, "cycle_count": 50}, state, None, "http://test")
    assert any("Stop-loss gap-down (Hedwig)" in f["title"] for f in report["findings"])


def test_live_market_pair_rank_prefers_active_liquid_pool_and_respects_preferred() -> None:
    from src.market.live_data import LiveMarketClient

    dead_big = TokenMarketData(
        mint="MINT1",
        symbol="STONK",
        name="STONK",
        pair_address="DEAD_POOL",
        price_usd=0.01,
        liquidity_usd=1_000_024.0,
        volume_5m_usd=0.0,
        volume_1h_usd=0.0,
        buys_5m=0,
        sells_5m=0,
    )
    active_liq = TokenMarketData(
        mint="MINT1",
        symbol="STONK",
        name="STONK",
        pair_address="ACTIVE_POOL",
        price_usd=0.01,
        liquidity_usd=389_798.0,
        volume_5m_usd=1_169.5,
        volume_1h_usd=9_854.35,
        buys_5m=8,
        sells_5m=7,
    )
    tiny_wash = TokenMarketData(
        mint="MINT1",
        symbol="STONK",
        name="STONK",
        pair_address="WASH_POOL",
        price_usd=0.01,
        liquidity_usd=2_000.0,
        volume_5m_usd=50_000.0,
        volume_1h_usd=200_000.0,
        buys_5m=50,
        sells_5m=50,
    )

    assert LiveMarketClient._pair_rank(active_liq) > LiveMarketClient._pair_rank(dead_big)
    assert LiveMarketClient._pair_rank(active_liq) > LiveMarketClient._pair_rank(tiny_wash)
    assert LiveMarketClient._pair_rank(dead_big) > LiveMarketClient._pair_rank(tiny_wash)
    # Preferred open-position pool overrides ranking to prevent false LP-drop exits
    assert LiveMarketClient._pair_rank(dead_big, "DEAD_POOL") > LiveMarketClient._pair_rank(active_liq, "DEAD_POOL")


def test_health_check_does_not_flag_ondemand_rugcheck_idle_as_stale() -> None:
    now = time.time()
    state = {
        "engine": {
            "running": True,
            "global_kill_switch": False,
            "cycle_count": 60,
            "last_cycle_ts": now - 5,
            "last_cycle_duration_ms": 900,
            "poll_interval_seconds": 35,
            "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 61.0, "sol_1h_pct": 0.5, "sol_5m_pct": 0.1},
            "last_error": "",
        },
        "feeds": {
            "dexscreener": {"status": "ok", "last_ok": now - 5, "error": ""},
            "rugcheck": {"status": "ok", "last_ok": now - 2000, "error": ""},
            "geckoterminal_1h": {"status": "ok", "last_ok": now - 1800, "error": ""},
            "rsi_swing_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "bb_reclaim_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "pb_reclaim_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "helius": {"status": "ok", "last_ok": now - 5, "error": ""},
        },
        "strategies": {
            "mean_reversion": {
                "equity_usd": 100.0,
                "total_pnl_pct": 0.0,
                "total_pnl_usd": 0.0,
                "closed_trades": 0,
                "open_positions_count": 1,
                "blocked_count": 0,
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
    report = analyze({"status": "ok", "running": True, "cycle_count": 60}, state, None, "http://test")
    assert not any("Feed stale: rugcheck" in f["title"] for f in report["findings"])
    assert report["overall"] == "OK"


def test_geckoterminal_429_triggers_backoff_cooldown() -> None:
    from src.strategies.squeeze_breakout import SqueezeBreakoutStrategy

    async def _run() -> None:
        market = AsyncMock()
        mr = MeanReversionStrategy(market=market)
        sq = SqueezeBreakoutStrategy(market=market)

        resp_429 = AsyncMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "150"}
        mr._client.get = AsyncMock(return_value=resp_429)
        sq._client.get = AsyncMock(return_value=resp_429)

        # First call hits 429 and arms backoff; second call skips network completely
        assert await mr._fetch_geckoterminal_mints() == []
        assert await mr._fetch_geckoterminal_mints() == []
        assert mr._client.get.await_count == 1
        assert "backing off 150s" in mr.health["geckoterminal"]["error"]

        candles1, used1 = await sq._fetch_5m_ohlcv("PAIR_1")
        candles2, used2 = await sq._fetch_5m_ohlcv("PAIR_2")
        assert candles1 == [] and used1 is True
        assert candles2 == [] and used2 is False
        assert sq._client.get.await_count == 1

        await mr.close()
        await sq.close()

    asyncio.run(_run())




def test_detect_bb_kc_squeeze_breakout_and_fakeout() -> None:
    # 25 tightly compressed bars (BB contracts well inside KC because H-L range is wide while closes are flat)
    candles = []
    for i in range(25):
        base = 100.0 + (0.05 if i % 2 == 0 else -0.05)
        candles.append([i * 300, base, base + 0.6, base - 0.6, base, 100.0])

    # Valid breakout bar: closes strongly above upper BB with 3.0x volume expansion
    valid = candles + [[25 * 300, 100.0, 101.2, 99.95, 101.1, 300.0]]
    res_ok = detect_bb_kc_squeeze(valid)
    assert res_ok["was_squeezed"] is True
    assert res_ok["breakout"] is True
    assert res_ok["vol_ratio"] >= 1.5
    assert res_ok["signal"] is True

    # Fakeout bar: low volume (0.8x) -> must reject
    low_vol = candles + [[25 * 300, 100.0, 101.2, 99.95, 101.1, 80.0]]
    assert detect_bb_kc_squeeze(low_vol)["signal"] is False

    # Rejected upper wick fakeout: high volume but closes near bottom of candle -> must reject
    wick = candles + [[25 * 300, 100.0, 102.0, 99.9, 100.25, 300.0]]
    assert detect_bb_kc_squeeze(wick)["signal"] is False


def test_evaluate_rsi_swing_entry_and_exit() -> None:
    from src.strategies.rsi_swing import evaluate_rsi_swing

    # Build a steady downtrend (pushes RSI < 35) followed by an inflection bounce
    closes = [100.0 - i * 2.0 for i in range(20)] + [64.0]
    candles = [[i * 3600, c, c + 1.0, c - 1.0, c, 1000.0] for i, c in enumerate(closes)]
    ev_buy = evaluate_rsi_swing(candles)
    assert ev_buy["buy"] is True
    assert ev_buy["sell"] is False
    assert ev_buy["prev_rsi"] < 35.0

    # Steady uptrend triggers full-swing exit (RSI >= 55)
    up_closes = [100.0 + i * 2.0 for i in range(22)]
    up_candles = [[i * 3600, c, c + 1.0, c - 1.0, c, 1000.0] for i, c in enumerate(up_closes)]
    ev_sell = evaluate_rsi_swing(up_candles)
    assert ev_sell["sell"] is True
    assert ev_sell["buy"] is False


def test_evaluate_bb_reclaim_entry_and_exit() -> None:
    from src.strategies.bb_reclaim import evaluate_bb_reclaim

    # Flat range -> sharp break below lower BB -> green reclaim back inside lower BB
    closes = [10.0 + (0.15 if i % 2 == 0 else -0.15) for i in range(22)] + [8.5, 9.75]
    candles = [[i * 3600, c - 0.1 if i == len(closes) - 1 else c, c + 0.2, c - 0.2, c, 1000.0] for i, c in enumerate(closes)]
    ev_buy = evaluate_bb_reclaim(candles)
    assert ev_buy["buy"] is True
    assert ev_buy["sell"] is False

    # Break above upper BB triggers full band-to-band swing exit
    up_closes = [10.0 + (0.15 if i % 2 == 0 else -0.15) for i in range(22)] + [10.2, 11.5]
    up_candles = [[i * 3600, c - 0.1, c + 0.2, c - 0.2, c, 1000.0] for i, c in enumerate(up_closes)]
    ev_sell = evaluate_bb_reclaim(up_candles)
    assert ev_sell["sell"] is True
    assert ev_sell["buy"] is False


def test_live_market_pair_rank_prefers_standard_quote_and_fetches_open_individually() -> None:
    from src.market.live_data import LiveMarketClient

    exotic_quote = TokenMarketData(
        mint="MINT_SKY",
        symbol="SKYNET",
        name="SKYNET",
        pair_address="EXOTIC_POOL",
        price_usd=0.004,
        liquidity_usd=250_000.0,
        volume_5m_usd=5_000.0,
        volume_1h_usd=50_000.0,
        buys_5m=20,
        sells_5m=10,
    )
    sol_quote = TokenMarketData(
        mint="MINT_SKY",
        symbol="SKYNET",
        name="SKYNET",
        pair_address="SOL_POOL",
        price_usd=0.0043,
        liquidity_usd=167_000.0,
        volume_5m_usd=1_100.0,
        volume_1h_usd=15_700.0,
        buys_5m=7,
        sells_5m=0,
    )
    assert LiveMarketClient._pair_rank(sol_quote, is_std_quote=True) > LiveMarketClient._pair_rank(
        exotic_quote, is_std_quote=False
    )


def test_paper_engine_two_tick_guard_blocks_single_outlier_tick_sl(tmp_path: Path) -> None:
    from src.config import AppConfig
    from src.engine.paper_trader import PaperTradingEngine
    from src.models import StrategySignal

    cfg = AppConfig(db_path=tmp_path / "test.db", wallets_path=tmp_path / "wallets.json")
    engine = PaperTradingEngine(cfg)
    mkt_entry = TokenMarketData(
        mint="MINT_SKYNET",
        symbol="SKYNET",
        name="SKYNET",
        pair_address="POOL_SOL",
        dex_id="meteora",
        price_usd=0.0045,
        liquidity_usd=167_000.0,
        volume_5m_usd=1_500.0,
        volume_1h_usd=15_000.0,
        url="https://dexscreener.com/solana/pool_sol",
    )
    sig = StrategySignal(
        strategy="smart_money",
        mint="MINT_SKYNET",
        symbol="SKYNET",
        name="SKYNET",
        side="BUY",
        confidence=0.85,
        source="helius_swap",
        reason="Test buy",
        market=mkt_entry,
        timestamp=time.time(),
    )
    with engine._conn() as conn:
        engine._execute_buy(conn, sig, 7.50)

    # Tick 1: corrupt -99% spike while LP stays intact ($167k) -> must NOT exit immediately
    bad_tick = TokenMarketData(
        mint="MINT_SKYNET",
        symbol="SKYNET",
        name="SKYNET",
        pair_address="POOL_SOL",
        dex_id="meteora",
        price_usd=2.5e-7,
        liquidity_usd=167_000.0,
    )
    engine.market.fetch_tokens_market_data = AsyncMock(return_value={"MINT_SKYNET": bad_tick})
    assert asyncio.run(engine._mark_to_market_and_exits(set())) == 0

    # Recovery tick resets outlier counter
    ok_tick = TokenMarketData(
        mint="MINT_SKYNET",
        symbol="SKYNET",
        name="SKYNET",
        pair_address="POOL_SOL",
        dex_id="meteora",
        price_usd=0.0043,
        liquidity_usd=167_000.0,
    )
    engine.market.fetch_tokens_market_data = AsyncMock(return_value={"MINT_SKYNET": ok_tick})
    assert asyncio.run(engine._mark_to_market_and_exits(set())) == 0

    # Two consecutive outlier ticks DO exit
    engine.market.fetch_tokens_market_data = AsyncMock(return_value={"MINT_SKYNET": bad_tick})
    assert asyncio.run(engine._mark_to_market_and_exits(set())) == 0
    assert asyncio.run(engine._mark_to_market_and_exits(set())) == 1
    asyncio.run(engine.close())


def test_smart_money_auto_mutes_wallet_after_two_distinct_flips(tmp_path: Path) -> None:
    market = AsyncMock()
    market.fetch_token_boosts.return_value = []
    market.fetch_token_profiles.return_value = []
    market.fetch_tokens_market_data.return_value = {
        "MINT_1": TokenMarketData(mint="MINT_1", symbol="M1", name="M1", price_usd=1.0, liquidity_usd=100_000.0),
        "MINT_2": TokenMarketData(mint="MINT_2", symbol="M2", name="M2", price_usd=1.0, liquidity_usd=100_000.0),
    }

    strat = SmartMoneyStrategy(market=market, wallets_path=tmp_path / "wallets.json", helius_api_key="test")
    strat.save_wallets([{"address": "FLIP_WALLET", "label": "Flipper", "weight": 1.0, "enabled": True}])
    now = time.time()
    strat._poll_wallet_helius = AsyncMock(
        return_value=[
            {"wallet": "FLIP_WALLET", "label": "Flipper", "mint": "MINT_1", "side": "BUY", "amount": 50.0, "signature": "s1", "source": "helius_swap", "timestamp": now - 60},
            {"wallet": "FLIP_WALLET", "label": "Flipper", "mint": "MINT_1", "side": "SELL", "amount": 50.0, "signature": "s2", "source": "helius_swap", "timestamp": now},
            {"wallet": "FLIP_WALLET", "label": "Flipper", "mint": "MINT_2", "side": "BUY", "amount": 50.0, "signature": "s3", "source": "helius_swap", "timestamp": now - 40},
            {"wallet": "FLIP_WALLET", "label": "Flipper", "mint": "MINT_2", "side": "SELL", "amount": 50.0, "signature": "s4", "source": "helius_swap", "timestamp": now},
        ]
    )
    asyncio.run(strat.scan())
    assert "FLIP_WALLET" in strat._muted_wallets

    # Next scan skips polling the muted wallet completely
    strat._poll_wallet_helius.reset_mock()
    asyncio.run(strat.scan())
    assert strat._poll_wallet_helius.await_count == 0
    asyncio.run(strat.close())



def test_1h_swing_relaxes_5m_flow_but_keeps_ghost_and_safety_gates() -> None:
    from src.config import RiskConfig
    from src.models import RugCheckReport, StrategySignal, TokenMarketData
    from src.risk.guardrails import RiskGuardrails

    gr = RiskGuardrails(RiskConfig())
    mkt = TokenMarketData(
        mint="So11111111111111111111111111111111111111112",
        symbol="TEST",
        name="Test Coin",
        price_usd=1.0,
        liquidity_usd=200_000.0,
        volume_5m_usd=900.0,  # Below $2,500 fast gate, above $500 1h swing ghost gate
        volume_1h_usd=25_000.0,
        pair_age_minutes=500.0,
        price_change_5m_pct=-0.3,
        price_change_1h_pct=-4.0,
        buys_5m=3,
        sells_5m=6,
        dex_id="raydium",
    )
    rug = RugCheckReport(
        mint=mkt.mint,
        available=True,
        score=100,
        mint_authority_active=False,
        freeze_authority_active=False,
        top10_holders_pct=30.0,
        single_holder_pct=5.0,
        risks=[],
    )
    sig = StrategySignal(
        strategy="rsi_swing",
        mint=mkt.mint,
        symbol=mkt.symbol,
        name=mkt.name,
        side="BUY",
        confidence=0.7,
        source="ohlcv_1h_rsi_swing",
        reason="1h RSI oversold turn",
        market=mkt,
        timestamp=time.time(),
    )
    dec = gr.evaluate_buy(
        signal=sig,
        equity_usd=100.0,
        cash_usd=100.0,
        open_positions=[],
        daily_pnl_usd=0.0,
        day_start_equity_usd=100.0,
        consecutive_losses=0,
        last_loss_ts=0.0,
        last_token_trade_ts=None,
        rug_report=rug,
        kill_switch_active=False,
    )
    assert dec.approved is True

    # Same signal on smart_money still gets blocked by 5m flow/volume gates
    sig_sm = StrategySignal(**{**sig.__dict__, "strategy": "smart_money"})
    dec_sm = gr.evaluate_buy(
        signal=sig_sm,
        equity_usd=100.0,
        cash_usd=100.0,
        open_positions=[],
        daily_pnl_usd=0.0,
        day_start_equity_usd=100.0,
        consecutive_losses=0,
        last_loss_ts=0.0,
        last_token_trade_ts=None,
        rug_report=rug,
        kill_switch_active=False,
    )
    assert dec_sm.approved is False


def test_excluded_base_symbols_blocks_lsts_and_governance_tokens() -> None:
    from src.strategies.ohlcv_cache import EXCLUDED_BASE_SYMBOLS

    for sym in ("JUPSOL", "JITOSOL", "MSOL", "RAY", "JUP", "ORCA", "JLP", "ORE"):
        assert sym in EXCLUDED_BASE_SYMBOLS


def test_paper_engine_blocks_duplicate_mint_across_strategies(tmp_path: Path) -> None:
    from src.config import AppConfig
    from src.engine.paper_trader import PaperTradingEngine
    from src.models import StrategySignal

    cfg = AppConfig(db_path=tmp_path / "test.db", wallets_path=tmp_path / "wallets.json")
    engine = PaperTradingEngine(cfg)
    mkt = TokenMarketData(
        mint="MINT_USELESS",
        symbol="USELESS",
        name="USELESS",
        dex_id="raydium",
        price_usd=0.11,
        liquidity_usd=2_000_000.0,
        volume_5m_usd=10_000.0,
        volume_1h_usd=100_000.0,
        pair_age_minutes=500.0,
        buys_5m=20,
        sells_5m=10,
    )
    sig_rsi = StrategySignal(
        strategy="rsi_swing_4h",
        mint="MINT_USELESS",
        symbol="USELESS",
        name="USELESS",
        side="BUY",
        confidence=0.8,
        source="cex_4h_rsi_swing_4h",
        reason="test",
        market=mkt,
        timestamp=time.time(),
    )
    with engine._conn() as conn:
        engine._execute_buy(conn, sig_rsi, 7.0)

    # Second strategy (donch_kc_4h) must skip because max_strategies_per_mint=1
    engine.market.fetch_rugcheck = AsyncMock()
    sig_bb = StrategySignal(**{**sig_rsi.__dict__, "strategy": "donch_kc_4h", "source": "cex_4h_donch_kc_4h"})
    asyncio.run(engine._process_buy_signal(sig_bb))
    assert engine.market.fetch_rugcheck.await_count == 0
    with engine._conn() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM positions WHERE mint='MINT_USELESS'").fetchone()[0]
    assert cnt == 1
    asyncio.run(engine.close())


def test_health_check_monitors_gecko_dedups_findings_and_requires_repeated_flips() -> None:
    now = time.time()
    state = {
        "engine": {
            "running": True,
            "global_kill_switch": False,
            "cycle_count": 100,
            "last_cycle_ts": now - 5,
            "last_cycle_duration_ms": 900,
            "poll_interval_seconds": 35,
            "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 60.0, "sol_1h_pct": 0.1, "sol_5m_pct": 0.1},
            "last_error": "",
        },
        "feeds": {
            "dexscreener": {"status": "ok", "last_ok": now - 5, "error": ""},
            "rugcheck": {"status": "ok", "last_ok": now - 5, "error": ""},
            "geckoterminal_1h": {"status": "degraded", "last_ok": now - 500, "error": "HTTP 429"},
            "rsi_swing_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "bb_reclaim_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "pb_reclaim_scan": {"status": "ok", "last_ok": now - 5, "error": ""},
            "helius": {"status": "ok", "last_ok": now - 5, "error": ""},
        },
        "strategies": {
            "rsi_swing": {
                "equity_usd": 100.0,
                "total_pnl_pct": 0.0,
                "total_pnl_usd": 0.0,
                "closed_trades": 0,
                "open_positions_count": 1,
                "blocked_count": 0,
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
        "recent_wallet_events": [
            {"label": "SwingW", "mint": "MINT_A", "side": "BUY", "timestamp": now - 100},
            {"label": "SwingW", "mint": "MINT_A", "side": "SELL", "timestamp": now - 20},
        ],
    }
    r1 = analyze({"status": "ok", "running": True, "cycle_count": 100}, state, None, "http://test")
    assert any("geckoterminal_1h" in f["title"] for f in r1["findings"])
    # Single isolated flip should NOT trigger WARN
    assert not any("flip-bot" in f["title"] for f in r1["findings"])
    assert r1["new_finding_count"] == len(r1["findings"])

    # Second run with identical findings -> 0 new findings
    prev = {
        "checked_at": now - 3600,
        "cycle_count": 50,
        "finding_keys": r1["finding_keys"],
        "strategies": {},
    }
    r2 = analyze({"status": "ok", "running": True, "cycle_count": 100}, state, prev, "http://test")
    assert r2["new_finding_count"] == 0

    # Adding a second flip on a different mint triggers repeated flip-bot WARN
    state["recent_wallet_events"].extend([
        {"label": "SwingW", "mint": "MINT_B", "side": "BUY", "timestamp": now - 120},
        {"label": "SwingW", "mint": "MINT_B", "side": "SELL", "timestamp": now - 30},
    ])
    r3 = analyze({"status": "ok", "running": True, "cycle_count": 100}, state, prev, "http://test")
    assert any("Repeated arb/flip-bot" in f["title"] for f in r3["findings"])
    assert r3["new_finding_count"] == 1


def test_ohlcv_1h_cache_persists_to_disk(tmp_path: Path) -> None:
    from src.strategies.ohlcv_cache import SharedOhlcv1hClient

    cache_file = tmp_path / "ohlcv_1h_cache.json"
    c1 = SharedOhlcv1hClient(cache_path=cache_file)
    sample = [[1700000000.0, 1.0, 1.1, 0.9, 1.05, 500.0]]
    c1._ohlcv_cache["PAIR_TEST"] = (time.time(), sample)
    c1._save_cache_to_disk()
    assert cache_file.exists()

    # New instance after restart immediately restores warm candles
    c2 = SharedOhlcv1hClient(cache_path=cache_file)
    assert "PAIR_TEST" in c2._ohlcv_cache
    assert c2._ohlcv_cache["PAIR_TEST"][1] == sample
    asyncio.run(c1.close())
    asyncio.run(c2.close())


def test_completed_1h_candles_drops_forming_bar_only() -> None:
    from src.strategies.ohlcv_cache import completed_1h_candles

    now = 1_798_500_000.0
    closed_bar = [now - 7200.0, 1.0, 1.1, 0.9, 1.05, 1000.0]
    prev_bar = [now - 3600.0, 1.05, 1.15, 1.0, 1.1, 1200.0]
    forming_bar = [now - 600.0, 1.1, 1.12, 1.09, 1.11, 150.0]  # only 10m elapsed

    trimmed = completed_1h_candles([closed_bar, prev_bar, forming_bar], now=now)
    assert len(trimmed) == 2
    assert trimmed[-1] == prev_bar

    # If last bar is already completed (>=3600s old), keep all
    assert len(completed_1h_candles([closed_bar, prev_bar], now=now)) == 2

    # Synthetic unit-test timestamps (< year 2020) are untouched
    synth = [[0.0, 1, 1, 1, 1, 10], [3600.0, 1, 1, 1, 1, 10]]
    assert completed_1h_candles(synth, now=now) == synth


def test_geckoterminal_429_escalates_exponentially_and_resets(tmp_path: Path) -> None:
    import httpx
    from src.strategies.ohlcv_cache import SharedOhlcv1hClient

    async def _run() -> None:
        client = SharedOhlcv1hClient(cache_path=tmp_path / "c.json")
        calls = {"n": 0}

        async def fake_get(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                return httpx.Response(429, headers={})
            return httpx.Response(
                200,
                json={"data": {"attributes": {"ohlcv_list": [[1700003600, 1, 1.2, 0.9, 1.1, 500]]}}},
            )

        client._client.get = fake_get  # type: ignore[method-assign]
        await client.get_1h_candles("PAIR1")
        assert client._consecutive_429 == 1
        assert "180s" in client.health["error"]

        # Force retry past backoff and spacing -> 2nd 429 escalates to 360s
        client._backoff_until = 0.0
        client._last_net_fetch_ts = 0.0
        await client.get_1h_candles("PAIR1")
        assert client._consecutive_429 == 2
        assert "360s" in client.health["error"]

        # 200 OK resets consecutive streak
        client._backoff_until = 0.0
        client._last_net_fetch_ts = 0.0
        candles, used_net = await client.get_1h_candles("PAIR1")
        assert used_net is True and len(candles) == 1
        assert client._consecutive_429 == 0
        assert client.health["status"] == "ok"
        await client.close()

    asyncio.run(_run())


def test_dog_swing_6_disabled_in_smart_wallets() -> None:
    import json

    wallets = json.loads(Path("data/smart_wallets.json").read_text(encoding="utf-8"))["wallets"]
    dog = [w for w in wallets if w["address"] == "24LxUByK4rQzJRW4qFmaoA3nbKt21YdoQwhEaywtSsC2"]
    assert len(dog) == 1
    assert dog[0]["enabled"] is False


def test_smart_money_helius_429_backoff_and_throttle(tmp_path: Path) -> None:
    import httpx
    from src.market.live_data import LiveMarketClient
    from src.strategies.smart_money import SmartMoneyStrategy

    async def _run() -> None:
        mkt = LiveMarketClient()
        sm = SmartMoneyStrategy(mkt, wallets_path=tmp_path / "w.json", helius_api_key="test-key")
        calls = {"n": 0}

        async def fake_get(*args, **kwargs):
            calls["n"] += 1
            req = httpx.Request("GET", "https://api.helius.xyz/v0/addresses/ADDR1/transactions")
            if calls["n"] == 1:
                return httpx.Response(429, text="rate limited", request=req)
            return httpx.Response(200, json=[], request=req)

        sm._client.get = fake_get  # type: ignore[method-assign]
        await sm._poll_wallet_helius("ADDR1", "W1")
        assert sm._helius_consecutive_429 == 1
        assert sm._helius_backoff_until > time.time() + 200
        assert "300s" in sm.health["helius"]["error"]
        assert "test-key" not in sm.health["helius"]["error"]

        # Second call during backoff must skip network completely
        await sm._poll_wallet_helius("ADDR1", "W1")
        assert calls["n"] == 1

        # Once backoff expires, 200 OK clears streak & restores ok status
        sm._helius_backoff_until = 0.0
        await sm._poll_wallet_helius("ADDR1", "W1")
        assert calls["n"] == 2
        assert sm._helius_consecutive_429 == 0
        assert sm.health["helius"]["status"] == "ok"
        await sm.close()
        await mkt.close()

    asyncio.run(_run())


def test_arena_v8_strategies_evaluate_cleanly() -> None:
    from src.research.lab_v7_tournament import Bar
    from src.strategies.arena_v8_strategies import (
        DonchKc4hStrategy,
        NfiBull1hStrategy,
        RsiSwing4hStrategy,
    )
    from src.strategies.cex_ohlcv_feed import SharedCexOhlcvFeed

    feed = SharedCexOhlcvFeed()
    bars = [Bar(1_700_000_000 + i * 14400, 100.0 + i * 0.2, 101.0 + i * 0.2, 99.0 + i * 0.2, 100.5 + i * 0.2, 50_000.0) for i in range(220)]
    feed._cache_4h["SOL"] = (time.time(), bars)
    feed._cache_1h["SOL"] = (time.time(), bars)
    feed._last_refresh_1h = time.time()
    feed._last_refresh_4h = time.time()
    feed.sol_regime = "BULL"

    async def _run() -> None:
        for cls in (DonchKc4hStrategy, RsiSwing4hStrategy, NfiBull1hStrategy):
            s = cls(feed)
            sigs, alerts = await s.scan()
            assert isinstance(sigs, list) and alerts == []
            assert s.health[f"{cls.NAME}_scan"]["status"] == "ok"
            assert s.health[f"{cls.NAME}_scan"]["items"] == 1
        await feed.close()

    asyncio.run(_run())


def test_limit_shadow_maker_equity_tracks_fee_savings(tmp_path: Path) -> None:
    from src.config import AppConfig
    from src.engine.paper_trader import PaperTradingEngine
    from src.models import StrategySignal

    cfg = AppConfig(db_path=tmp_path / "test.db", wallets_path=tmp_path / "wallets.json")
    eng = PaperTradingEngine(cfg)
    cex_mkt = TokenMarketData(
        mint="CEX:SOL",
        symbol="SOL",
        name="SOL (Spot/Perp)",
        dex_id="jupiter",
        price_usd=100.0,
        liquidity_usd=5_000_000.0,
        volume_5m_usd=100_000.0,
        volume_1h_usd=1_000_000.0,
        pair_age_minutes=500_000.0,
    )
    cex_sig = StrategySignal(
        strategy="donch_kc_4h",
        mint="CEX:SOL",
        symbol="SOL",
        name="SOL (Spot/Perp)",
        side="BUY",
        confidence=0.8,
        source="cex_4h_donch_kc_4h",
        reason="test",
        market=cex_mkt,
        timestamp=time.time(),
    )
    dex_mkt = TokenMarketData(
        mint="So11111111111111111111111111111111111111112",
        symbol="MEME",
        name="Meme",
        dex_id="raydium",
        price_usd=1.0,
        liquidity_usd=200_000.0,
        volume_5m_usd=50_000.0,
        volume_1h_usd=200_000.0,
        pair_age_minutes=5_000.0,
    )
    dex_sig = StrategySignal(
        strategy="smart_money",
        mint=dex_mkt.mint,
        symbol="MEME",
        name="Meme",
        side="BUY",
        confidence=0.8,
        source="smart_money",
        reason="test",
        market=dex_mkt,
        timestamp=time.time(),
    )
    with eng._conn() as conn:
        cex_fill = eng._execute_buy(conn, cex_sig, 8.0)
        dex_fill = eng._execute_buy(conn, dex_sig, 8.0)
    # CEX strategies now execute on Maker limits (5 bps/leg, 0 bps slippage, $0 gas)
    assert cex_fill["fee_usd"] == 0.004
    assert cex_fill["price"] == 100.0
    # smart_money Solana DEX trades keep full AMM fees + slippage + gas
    assert dex_fill["fee_usd"] > 0.025
    assert dex_fill["price"] > 1.0
    asyncio.run(eng.close())


def test_hyperliquid_feed_parses_k_prefix_and_oi_usd() -> None:
    from src.strategies.hyperliquid_feed import HyperliquidFeed

    feed = HyperliquidFeed()
    sample = [
        {"universe": [{"name": "SOL"}, {"name": "kPEPE"}]},
        [
            {"funding": "0.0000125", "openInterest": "1000", "markPx": "60.0", "dayNtlVlm": "50000000"},
            {"funding": "-0.00002", "openInterest": "1000000", "markPx": "0.004", "dayNtlVlm": "3000000"},
        ],
    ]
    feed._markets = feed.parse_response(sample)
    sol = feed.get_ctx("CEX:SOL")
    pepe = feed.get_ctx("PEPE")
    assert sol is not None and sol["open_interest_usd"] == 60000.0
    assert pepe is not None and pepe["funding_rate_1h"] == -0.00002
    assert pepe["open_interest_usd"] == 4000.0
    assert feed.get_ctx("DOESNOTEXIST") is None


def test_smart_money_2h_convergence_and_anti_chase() -> None:
    from unittest.mock import MagicMock
    from src.strategies.smart_money import SmartMoneyStrategy

    mock_market = MagicMock()
    mock_market.fetch_token_boosts = AsyncMock(return_value=[])
    mock_market.fetch_token_profiles = AsyncMock(return_value=[])

    strat = SmartMoneyStrategy(mock_market, wallets_path=Path("/tmp/no_wallets.json"), helius_api_key="k")
    now = time.time()
    strat._recent_buys_2h["MINT_A"] = {"W1": ("Wallet 1", now - 1800)}
    strat._last_wallet_poll_ts = now  # skip live RPC
    # Verify anti-chase blocks +20% 1h candle
    pumped_mkt = TokenMarketData(
        mint="MINT_A", symbol="AAA", name="AAA", price_usd=1.0, liquidity_usd=200_000.0,
        price_change_1h_pct=20.0, price_change_5m_pct=2.0,
    )
    mock_market.fetch_tokens_market_data = AsyncMock(return_value={"MINT_A": pumped_mkt})
    strat._poll_wallet_helius = AsyncMock(return_value=[
        {"wallet": "W2", "label": "Wallet 2", "mint": "MINT_A", "side": "BUY", "amount": 100.0, "signature": "s2", "source": "helius_swap", "timestamp": now}
    ])
    strat._has_new_signature = AsyncMock(return_value=True)
    strat._last_wallet_poll_ts = 0.0
    strat.load_wallets = lambda: [{"address": "W2", "label": "Wallet 2", "enabled": True}]
    sigs, _ = asyncio.run(strat.scan())
    assert len([s for s in sigs if s.side == "BUY"]) == 0  # blocked by anti-chase

    # Calm candle -> allowed with 2-wallet 2h convergence boost (conf >= 0.90)
    calm_mkt = TokenMarketData(
        mint="MINT_A", symbol="AAA", name="AAA", price_usd=1.0, liquidity_usd=200_000.0,
        price_change_1h_pct=4.0, price_change_5m_pct=1.0,
    )
    mock_market.fetch_tokens_market_data = AsyncMock(return_value={"MINT_A": calm_mkt})
    strat._last_wallet_poll_ts = 0.0
    sigs2, _ = asyncio.run(strat.scan())
    buys = [s for s in sigs2 if s.side == "BUY"]
    assert len(buys) == 1
    assert buys[0].metadata["wallet_convergence"] == 2
    assert buys[0].confidence >= 0.90


def test_dynamic_binance_pair_filter_excludes_stables_non_ascii_and_low_vol() -> None:
    from src.strategies.cex_ohlcv_feed import filter_dynamic_binance_pairs

    rows = [
        {"symbol": "USDCUSDT", "quoteVolume": "900000000", "lastPrice": "1.0"},
        {"symbol": "BTCUPUSDT", "quoteVolume": "50000000", "lastPrice": "10.0"},
        {"symbol": "币安人生USDT", "quoteVolume": "15000000", "lastPrice": "0.2"},
        {"symbol": "TINYUSDT", "quoteVolume": "500000", "lastPrice": "0.01"},
        {"symbol": "PUMPUSDT", "quoteVolume": "45000000", "lastPrice": "0.005"},
        {"symbol": "HYPEUSDT", "quoteVolume": "80000000", "lastPrice": "22.0"},
        {"symbol": "SOXLBUSDT", "quoteVolume": "25000000", "lastPrice": "12.0"},
    ]
    out = filter_dynamic_binance_pairs(rows, min_quote_vol_usd=2_000_000.0, max_pairs=10)
    assert out == [("HYPE", "HYPEUSDT"), ("PUMP", "PUMPUSDT")]


def test_health_check_parses_realized_pnl_and_v8_winning_exits() -> None:
    import time
    from src.tools import health_check

    now = time.time()
    health = {"running": True, "cycle_count": 500}
    trades = [
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "HOME", "reason": "SCALP_TP (+5.49%)", "realized_pnl_usd": 0.42, "fee_usd": 0.03, "timestamp": now - 60},
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "ZEC", "reason": "SCALP_TP (+1.97%)", "realized_pnl_usd": 0.14, "fee_usd": 0.03, "timestamp": now - 50},
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "TAO", "reason": "SCALP_TP (+3.47%)", "realized_pnl_usd": 0.25, "fee_usd": 0.03, "timestamp": now - 40},
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "WIF", "reason": "SCALP_TIME_60M (+0.02%)", "realized_pnl_usd": -0.05, "fee_usd": 0.03, "timestamp": now - 30},
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "ORCA", "reason": "SCALP_TIME_60M (+0.04%)", "realized_pnl_usd": -0.06, "fee_usd": 0.03, "timestamp": now - 20},
        {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "ACT", "reason": "SCALP_TIME_60M (-0.53%)", "realized_pnl_usd": -0.09, "fee_usd": 0.03, "timestamp": now - 10},
    ]
    state = {
        "engine": {
            "running": True,
            "global_kill_switch": False,
            "cycle_count": 500,
            "last_cycle_ts": now - 5,
            "last_cycle_duration_ms": 1200,
            "macro_regime_v8": "CHOP",
            "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 60.0, "sol_1h_pct": 0.1, "sol_5m_pct": 0.05},
        },
        "feeds": {
            k: {"status": "ok", "last_ok": now - 5, "error": ""}
            for k in (
                "dexscreener", "rugcheck", "cex_ohlcv_feed", "hyperliquid_oi_funding",
                "donch_kc_4h_scan", "rsi_swing_4h_scan", "nfi_bull_1h_scan",
                "crash_bounce_1h_scan", "scalp_5m_lab_scan", "helius",
            )
        },
        "strategies": {
            "scalp_5m_lab": {
                "equity_usd": 100.61, "limit_shadow_equity_usd": 101.00, "limit_fee_saved_usd": 0.39,
                "total_pnl_pct": 0.61, "closed_trades": 6, "open_positions_count": 0, "blocked_count": 0,
                "total_fees_usd": 0.60, "win_rate_pct": 50.0, "profit_factor": 1.85,
                "expectancy_usd": 0.10, "max_drawdown_pct": 0.2, "paused": False,
            },
            "nfi_bull_1h": {
                "equity_usd": 100.0, "limit_shadow_equity_usd": 100.0, "limit_fee_saved_usd": 0.0,
                "total_pnl_pct": 0.0, "closed_trades": 0, "open_positions_count": 0, "blocked_count": 0,
                "total_fees_usd": 0.0, "win_rate_pct": 0.0, "profit_factor": 0.0,
                "expectancy_usd": 0.0, "max_drawdown_pct": 0.0, "paused": False,
            },
        },
        "positions": [],
        "trades": trades,
        "blocked_events": [],
        "injection_alerts": [],
        "wallets": [],
        "recent_wallet_events": [],
    }
    report = health_check.analyze(health, state, None, "https://example.test")
    titles = [f["title"] for f in report["findings"]]
    assert not any("$0 gross wins" in t for t in titles), titles
    assert not any("zero winning-target exits" in t for t in titles), titles
    nfi_hint = next(f["detail"] for f in report["findings"] if "nfi_bull_1h" in f["title"])
    assert "macro_regime_v8=CHOP" in nfi_hint


def test_cex_ohlcv_feed_memoizes_indicators() -> None:
    from src.research.lab_v7_tournament import Bar
    from src.strategies.cex_ohlcv_feed import SharedCexOhlcvFeed

    feed = SharedCexOhlcvFeed()
    bars = [Bar(i * 3600, 10.0, 10.5, 9.8, 10.1 + (i % 5) * 0.1, 1000.0) for i in range(60)]
    ind1 = feed.get_indicators("1h", "SOL", bars)
    ind2 = feed.get_indicators("1h", "SOL", bars)
    assert ind1 is ind2
    bars_next = bars + [Bar(60 * 3600, 10.2, 10.8, 10.0, 10.6, 1500.0)]
    ind3 = feed.get_indicators("1h", "SOL", bars_next)
    assert ind3 is not ind1


def test_cex_ohlcv_feed_fetch_live_prices_parses_and_caches() -> None:
    import asyncio
    from src.strategies.cex_ohlcv_feed import SharedCexOhlcvFeed

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> list[dict[str, str]]:
            return [
                {"symbol": "SUPERUSDT", "price": "0.0992"},
                {"symbol": "WLDUSDT", "price": "0.2525"},
                {"symbol": "SOLBTC", "price": "0.0012"},
            ]

    class _FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        async def get(self, url: str, timeout: float = 6.0) -> _FakeResp:
            self.calls += 1
            return _FakeResp()

    feed = SharedCexOhlcvFeed()
    fake = _FakeClient()
    feed._client = fake  # type: ignore[assignment]

    p1 = asyncio.run(feed.fetch_live_prices(["SUPER", "WLD", "OKXONLY"]))
    p2 = asyncio.run(feed.fetch_live_prices(["SUPER"]))
    assert p1 == {"SUPER": 0.0992, "WLD": 0.2525}
    assert p2 == {"SUPER": 0.0992}
    assert fake.calls == 1


def test_health_check_stable_finding_keys_dedup_across_cycles() -> None:
    import time
    from src.tools import health_check

    now = time.time()

    def _state(cycles: int, eq: float, pf: float, exp: float, fees: float) -> dict:
        return {
            "engine": {
                "running": True, "global_kill_switch": False, "cycle_count": cycles,
                "last_cycle_ts": now - 5, "last_cycle_duration_ms": 900,
                "macro_regime_v8": "CHOP",
                "sol_regime": {"regime": "RISK_ON", "sol_price_usd": 60.0, "sol_1h_pct": 0.1, "sol_5m_pct": 0.05},
            },
            "feeds": {
                k: {"status": "ok", "last_ok": now - 5, "error": ""}
                for k in (
                    "dexscreener", "rugcheck", "cex_ohlcv_feed", "hyperliquid_oi_funding",
                    "donch_kc_4h_scan", "rsi_swing_4h_scan", "nfi_bull_1h_scan",
                    "crash_bounce_1h_scan", "scalp_5m_lab_scan", "helius",
                )
            },
            "strategies": {
                "nfi_bull_1h": {
                    "equity_usd": 100.0, "limit_shadow_equity_usd": 100.0, "limit_fee_saved_usd": 0.0,
                    "total_pnl_pct": 0.0, "closed_trades": 0, "open_positions_count": 0, "blocked_count": 0,
                    "total_fees_usd": 0.0, "win_rate_pct": 0.0, "profit_factor": 0.0,
                    "expectancy_usd": 0.0, "max_drawdown_pct": 0.0, "paused": False,
                },
                "scalp_5m_lab": {
                    "equity_usd": eq, "limit_shadow_equity_usd": 100.5, "limit_fee_saved_usd": 1.2,
                    "total_pnl_pct": eq - 100.0, "closed_trades": 10, "open_positions_count": 0, "blocked_count": 0,
                    "total_fees_usd": fees, "win_rate_pct": 30.0, "profit_factor": pf,
                    "expectancy_usd": exp, "max_drawdown_pct": 0.5, "consecutive_losses": 5, "paused": False,
                },
            },
            "positions": [],
            "trades": [
                {"strategy": "scalp_5m_lab", "side": "SELL", "symbol": "RED", "reason": "SCALP_TP (+1.27%)", "realized_pnl_usd": 0.05, "fee_usd": 0.03, "timestamp": now - 10},
            ],
            "blocked_events": [],
            "injection_alerts": [],
            "wallets": [],
            "recent_wallet_events": [],
        }

    r1 = health_check.analyze({"running": True, "cycle_count": 700}, _state(700, 99.5, 0.69, -0.02, 1.2), None, "https://example.test")
    assert r1["new_finding_count"] > 0
    prev = {"cycle_count": 700, "checked_at": now - 3600, "finding_keys": r1["finding_keys"], "strategies": r1["strategies"]}
    r2 = health_check.analyze({"running": True, "cycle_count": 1061}, _state(1061, 98.2, 0.34, -0.05, 2.0), prev, "https://example.test")
    assert r2["new_finding_count"] == 0, [f for f in r2["findings"] if f.get("is_new")]
