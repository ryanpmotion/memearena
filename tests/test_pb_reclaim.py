from __future__ import annotations

from src.config import RiskConfig
from src.models import RugCheckReport, StrategySignal, TokenMarketData
from src.risk.guardrails import RiskGuardrails
from src.strategies.pb_reclaim import evaluate_pb_reclaim


def _make_candle(ts: float, o: float, h: float, l: float, c: float, v: float) -> list[float]:
    return [ts, o, h, l, c, v]


def test_pb_reclaim_triggers_on_10_to_20pct_green_volume_reclaim() -> None:
    candles: list[list[float]] = []
    # 24 baseline bars with a peak high of 1.00 and steady volume 100
    for i in range(24):
        candles.append(_make_candle(i * 3600.0, 0.90, 1.00 if i == 10 else 0.94, 0.88, 0.91, 100.0))
    # Pullback bar down at ~0.83 (-17% from 1.00 high)
    candles.append(_make_candle(24 * 3600.0, 0.85, 0.86, 0.82, 0.83, 100.0))
    # Green reclaim bar closing at 0.86 (-14% from 1.00 high), > prior close 0.83, vol 120 (1.2x)
    candles.append(_make_candle(25 * 3600.0, 0.83, 0.87, 0.82, 0.86, 120.0))

    ev = evaluate_pb_reclaim(candles)
    assert ev["buy"] is True
    assert -20.0 <= ev["pullback_pct"] <= -10.0
    assert ev["vol_ratio"] >= 0.90


def test_pb_reclaim_rejects_red_candle_low_volume_and_out_of_range() -> None:
    base = [_make_candle(i * 3600.0, 0.90, 1.00 if i == 10 else 0.94, 0.88, 0.91, 100.0) for i in range(25)]

    # Red candle in pullback zone
    red = base + [_make_candle(25 * 3600.0, 0.88, 0.88, 0.83, 0.85, 120.0)]
    assert evaluate_pb_reclaim(red)["buy"] is False

    # Low volume green reclaim
    low_vol = base + [_make_candle(25 * 3600.0, 0.83, 0.87, 0.82, 0.86, 50.0)]
    assert evaluate_pb_reclaim(low_vol)["buy"] is False

    # Too shallow (-5% from high)
    shallow = base + [_make_candle(25 * 3600.0, 0.92, 0.96, 0.91, 0.95, 120.0)]
    assert evaluate_pb_reclaim(shallow)["buy"] is False

    # Too deep (-30% from high — falling knife)
    deep = base + [_make_candle(25 * 3600.0, 0.67, 0.71, 0.66, 0.70, 120.0)]
    assert evaluate_pb_reclaim(deep)["buy"] is False


def test_pb_reclaim_triggers_rsi_exit_on_strong_uptrend() -> None:
    candles = [_make_candle(i * 3600.0, 1.0 + i * 0.05, 1.06 + i * 0.05, 0.99 + i * 0.05, 1.05 + i * 0.05, 120.0) for i in range(28)]
    ev = evaluate_pb_reclaim(candles)
    assert ev["sell"] is True
    assert ev["rsi"] >= 55.0


def test_pb_reclaim_relaxes_only_5m_noise_gates_and_keeps_rug_gates() -> None:
    g = RiskGuardrails(RiskConfig())
    mkt = TokenMarketData(
        mint="MintPBReclaim111111111111111111111111111111",
        symbol="TESTPB",
        name="Test Pullback",
        price_usd=1.0,
        liquidity_usd=150_000.0,
        volume_5m_usd=800.0,      # passes 1h swing $500 ghost guard (would fail 5m $2,500)
        volume_1h_usd=40_000.0,
        pair_age_minutes=600.0,
        price_change_5m_pct=1.0,
        buys_5m=2,                # weak 5m flow skipped for 1h swing
        sells_5m=5,
        dex_id="raydium",
    )
    sig = StrategySignal(
        strategy="pb_reclaim",
        mint=mkt.mint,
        symbol=mkt.symbol,
        name=mkt.name,
        side="BUY",
        confidence=0.75,
        source="ohlcv_1h_pb_reclaim",
        reason="1h pullback reclaim test",
        market=mkt,
        timestamp=1.0,
    )
    good_rug = RugCheckReport(
        mint=mkt.mint,
        available=True,
        score=500,
        risk_level="Good",
        mint_authority_active=False,
        freeze_authority_active=False,
        top10_holders_pct=30.0,
        single_holder_pct=8.0,
        risks=[],
    )
    dec_ok = g.evaluate_buy(
        signal=sig,
        equity_usd=100.0,
        cash_usd=100.0,
        open_positions=[],
        daily_pnl_usd=0.0,
        day_start_equity_usd=100.0,
        consecutive_losses=0,
        last_loss_ts=0.0,
        last_token_trade_ts=None,
        rug_report=good_rug,
        kill_switch_active=False,
    )
    assert dec_ok.approved is True

    # RugCheck mint authority STILL blocks pb_reclaim (hard guardrail intact)
    bad_rug = RugCheckReport(
        mint=mkt.mint,
        available=True,
        score=500,
        risk_level="Danger",
        mint_authority_active=True,
        freeze_authority_active=False,
        top10_holders_pct=30.0,
        single_holder_pct=8.0,
        risks=[],
    )
    dec_bad = g.evaluate_buy(
        signal=sig,
        equity_usd=100.0,
        cash_usd=100.0,
        open_positions=[],
        daily_pnl_usd=0.0,
        day_start_equity_usd=100.0,
        consecutive_losses=0,
        last_loss_ts=0.0,
        last_token_trade_ts=None,
        rug_report=bad_rug,
        kill_switch_active=False,
    )
    assert dec_bad.approved is False
    assert dec_bad.checks["mint_authority_revoked"] is False
