from __future__ import annotations

from pathlib import Path

import pytest

from src.engine.major_engine import MAKER_LEG_FEE, TAKER_LEG_FEE, MajorArenaEngine
from src.strategies.major_strategies import MAJOR_STRATEGY_META, MajorSignal


def test_major_engine_long_and_short_pnl_and_shadow_taker(tmp_path: Path) -> None:
    eng = MajorArenaEngine(db_path=tmp_path / "major_test.db")
    try:
        # LONG +10% trade on BTC
        sig_long = MajorSignal(
            strategy="donch_kc_4h_bull",
            symbol="BTC",
            action="OPEN",
            direction="LONG",
            price=100.0,
            reason="test long",
            regime="BULL",
        )
        assert eng._open_position(sig_long, {"BTC": 100.0})
        pos = eng._open_positions("donch_kc_4h_bull")[0]
        eng._close_position(pos, 110.0, "TAKE_PROFIT", "BULL")

        snap = eng.get_snapshot()
        p_long = snap["portfolios"]["donch_kc_4h_bull"]
        # Entry notional $12, +10% gross = $13.20; exit fee = 13.20 * 0.0005 = 0.0066
        expected_eq = 100.0 - 12.0 + (12.0 * 1.10 * (1.0 - MAKER_LEG_FEE))
        assert abs(p_long["equity_usd"] - round(expected_eq, 2)) <= 0.02
        assert p_long["taker_shadow_equity_usd"] < p_long["equity_usd"]
        assert p_long["closed_count"] == 1
        assert p_long["win_rate_pct"] == 100.0

        # SHORT +10% gain (price drops 100 -> 90) on ETH
        sig_short = MajorSignal(
            strategy="chop_squeeze_breakout_4h",
            symbol="ETH",
            action="OPEN",
            direction="SHORT",
            price=100.0,
            reason="test short",
            regime="CHOP",
        )
        assert eng._open_position(sig_short, {"ETH": 100.0})
        pos_s = eng._open_positions("chop_squeeze_breakout_4h")[0]
        assert float(pos_s["stop_price"]) > 100.0
        eng._close_position(pos_s, 90.0, "COVER", "CHOP")

        snap2 = eng.get_snapshot()
        p_short = snap2["portfolios"]["chop_squeeze_breakout_4h"]
        assert p_short["pnl_usd"] > 1.10
        assert p_short["taker_shadow_equity_usd"] < p_short["equity_usd"]
        assert len(MAJOR_STRATEGY_META) == 6
        assert snap2["combined"]["cap_for_15_usd"] > 0
        assert snap2["combined"]["cap_for_20_usd"] > snap2["combined"]["cap_for_15_usd"]
    finally:
        eng._conn.close()


def test_major_engine_reset_clears_state(tmp_path: Path) -> None:
    eng = MajorArenaEngine(db_path=tmp_path / "major_reset.db")
    try:
        sig = MajorSignal("donch_turtle_4h_bull", "SOL", "OPEN", "LONG", 150.0, "test", "BULL")
        assert eng._open_position(sig, {"SOL": 150.0})
        assert len(eng._open_positions("donch_turtle_4h_bull")) == 1
        eng.reset_arena()
        assert len(eng._open_positions("donch_turtle_4h_bull")) == 0
        snap = eng.get_snapshot()
        assert snap["combined"]["equity_usd"] == 600.0
    finally:
        eng._conn.close()


def test_major_routes_registered() -> None:
    from src.web.server import app

    paths = {r.path for r in app.routes}
    assert "/major" in paths
    assert "/api/major/state" in paths
    assert "/api/major/poll" in paths
    assert "/" in paths
    assert "/api/state" in paths


def test_major_health_check_and_shadow_2x() -> None:
    from src.tools.health_check import analyze_major

    fake_state = {
        "running": True,
        "cycle_count": 5,
        "last_cycle_ts": 1000.0,
        "last_error": "",
        "btc_regime": "BULL",
        "btc_price": 95000.0,
        "paxg_price": 2650.0,
        "feed": {"status": "ok", "items": 16},
        "combined": {"equity_usd": 505.0, "pnl_pct": 1.0, "shadow_2x_equity_usd": 510.0},
        "portfolios": {
            "donch_kc_4h_bull": {"equity_usd": 105.0, "pnl_pct": 5.0, "open_count": 1, "closed_count": 2, "direction": "LONG", "max_dd_pct": 2.0}
        },
    }
    summary, findings = analyze_major(fake_state, prev_major={"cycle_count": 4}, now=1100.0)
    assert summary is not None
    assert summary["btc_regime"] == "BULL"
    assert summary["shadow_2x_equity_usd"] == 510.0
    assert findings == []

    # Stalled cycle triggers CRITICAL
    _, stall_findings = analyze_major(fake_state, prev_major={"cycle_count": 5}, now=2500.0)
    assert any(f["severity"] == "CRITICAL" for f in stall_findings)


def test_major_feed_fetch_live_prices_parses_and_caches() -> None:
    import asyncio
    from src.research.major_lab import Bar
    from src.strategies.major_feed import MajorMarketFeed

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> list[dict[str, str]]:
            return [
                {"symbol": "BTCUSDT", "price": "49123.5"},
                {"symbol": "PAXGUSDT", "price": "3530.0"},
                {"symbol": "ETHUSDT", "price": "2405.2"},
            ]

    class _FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        async def get(self, url: str, timeout: float = 6.0) -> _FakeResp:
            self.calls += 1
            return _FakeResp()

    feed = MajorMarketFeed()
    feed._cache_1h["BTC"] = [Bar(1, 48000.0, 48500.0, 47900.0, 48100.0, 100.0)]
    feed._cache_1h["PAXG"] = [Bar(1, 3500.0, 3520.0, 3490.0, 3510.0, 50.0)]
    fake = _FakeClient()
    feed._client = fake  # type: ignore[assignment]

    p1 = asyncio.run(feed.fetch_live_prices())
    p2 = asyncio.run(feed.fetch_live_prices())
    assert p1["BTC"] == 49123.5
    assert p1["PAXG"] == 3530.0
    assert feed.btc_price == 49123.5
    assert feed.paxg_price == 3530.0
    assert p2["BTC"] == 49123.5
    assert fake.calls == 1
