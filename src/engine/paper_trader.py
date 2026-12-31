from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AppConfig, CONFIG
from src.market.live_data import LiveMarketClient
from src.models import RugCheckReport, StrategySignal
from src.risk.guardrails import RiskGuardrails, dex_swap_fee_bps
from src.strategies.arena_v8_strategies import (
    CrashBounce1hStrategy,
    DonchKc4hStrategy,
    NfiBull1hStrategy,
    RsiSwing4hStrategy,
)
from src.strategies.cex_ohlcv_feed import SharedCexOhlcvFeed
from src.strategies.hyperliquid_feed import HyperliquidFeed
from src.strategies.scalp_5m_lab import Scalp5mLabStrategy
from src.strategies.smart_money import SmartMoneyStrategy

STRATEGIES = ("donch_kc_4h", "rsi_swing_4h", "nfi_bull_1h", "crash_bounce_1h", "scalp_5m_lab", "smart_money")
SWING_STRATEGIES = ("donch_kc_4h", "rsi_swing_4h", "nfi_bull_1h", "crash_bounce_1h", "scalp_5m_lab")
CHAMPION_CEX_STRATEGIES = frozenset(SWING_STRATEGIES)

# Execution venue: CEX/Hyperliquid Maker limits for CEX:* strategies (0.10% RT = 5 bps/leg, $0 gas, 0 bps slip)
# Matches MajorArena (/major) cost model. Solana DEX strategies (smart_money) keep full AMM fees + gas.
CEX_MAKER_LEG_FEE_BPS = 5
CEX_MAKER_SLIPPAGE_BPS = 0


class PaperTradingEngine:
    """Real-time dual-strategy paper trading arena with SQLite persistence."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        self.cfg = config
        self.db_path: Path = config.db_path
        self.guardrails = RiskGuardrails(config.risk)
        self.market = LiveMarketClient()
        self.cex_feed = SharedCexOhlcvFeed(cache_ttl_1h=600.0, cache_ttl_4h=1800.0)
        self.hl_feed = HyperliquidFeed(cache_ttl_seconds=300.0)
        self.rival_strategy = DonchKc4hStrategy(self.cex_feed)
        self.breakout_strategy = RsiSwing4hStrategy(self.cex_feed)
        self.pullback_strategy = NfiBull1hStrategy(self.cex_feed)
        self.crash_strategy = CrashBounce1hStrategy(self.cex_feed)
        self.scalp_strategy = Scalp5mLabStrategy(self.cex_feed)
        self.smart_strategy = SmartMoneyStrategy(
            self.market,
            wallets_path=config.wallets_path,
            solana_rpc_url=config.solana_rpc_url,
            helius_api_key=config.helius_api_key,
        )
        self.running = True
        self.global_kill_switch = False
        self.strategy_paused: dict[str, bool] = {s: False for s in STRATEGIES}
        self.last_cycle_ts = 0.0
        self.last_cycle_duration_ms = 0
        self.cycle_count = 0
        self.last_error = ""
        self._rug_reject_cache: dict[str, float] = {}
        self._transient_reject_cache: dict[tuple[str, str], float] = {}
        self._sl_outlier_ticks: dict[int, int] = {}
        self.sol_regime: dict[str, Any] = {"regime": "UNKNOWN", "sol_1h_pct": 0.0, "sol_price_usd": 0.0, "size_mult": 1.0}
        self._lock = asyncio.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def _today_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    strategy TEXT PRIMARY KEY,
                    cash_usd REAL NOT NULL,
                    starting_bankroll_usd REAL NOT NULL,
                    day_key TEXT NOT NULL,
                    day_start_equity_usd REAL NOT NULL,
                    consecutive_losses INTEGER NOT NULL DEFAULT 0,
                    last_loss_ts REAL NOT NULL DEFAULT 0.0,
                    realized_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    total_fees_usd REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy TEXT NOT NULL,
                    mint TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    qty REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_value_usd REAL NOT NULL,
                    current_price REAL NOT NULL,
                    current_value_usd REAL NOT NULL,
                    peak_price REAL NOT NULL,
                    entry_ts REAL NOT NULL,
                    entry_reason TEXT NOT NULL,
                    source TEXT NOT NULL,
                    url TEXT NOT NULL,
                    UNIQUE(strategy, mint)
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy TEXT NOT NULL,
                    mint TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty REAL NOT NULL,
                    price REAL NOT NULL,
                    gross_usd REAL NOT NULL,
                    fee_usd REAL NOT NULL,
                    slippage_bps INTEGER NOT NULL,
                    net_usd REAL NOT NULL,
                    realized_pnl_usd REAL,
                    reason TEXT NOT NULL,
                    source TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy TEXT NOT NULL,
                    equity_usd REAL NOT NULL,
                    cash_usd REAL NOT NULL,
                    open_value_usd REAL NOT NULL,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS blocked_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy TEXT NOT NULL,
                    mint TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_injection INTEGER NOT NULL DEFAULT 0,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS injection_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy TEXT NOT NULL,
                    mint TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    flags_json TEXT NOT NULL,
                    blocked INTEGER NOT NULL,
                    preview TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS token_cooldowns (
                    strategy TEXT NOT NULL,
                    mint TEXT NOT NULL,
                    last_trade_ts REAL NOT NULL,
                    cooldown_seconds INTEGER NOT NULL DEFAULT 3600,
                    PRIMARY KEY(strategy, mint)
                );
                """
            )
            # Safe schema migrations for existing v1 databases
            self._ensure_column(conn, "positions", "entry_liquidity_usd", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "positions", "peak_liquidity_usd", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "positions", "entry_volume_5m_usd", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "positions", "breakeven_locked", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "positions", "tp1_hit", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "positions", "dex_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "token_cooldowns", "cooldown_seconds", "INTEGER NOT NULL DEFAULT 3600")

            now = time.time()
            today = self._today_key()
            for strat in STRATEGIES:
                row = conn.execute("SELECT strategy FROM portfolios WHERE strategy=?", (strat,)).fetchone()
                if not row:
                    conn.execute(
                        """
                        INSERT INTO portfolios (
                            strategy, cash_usd, starting_bankroll_usd, day_key,
                            day_start_equity_usd, consecutive_losses, last_loss_ts,
                            realized_pnl_usd, total_fees_usd
                        ) VALUES (?, ?, ?, ?, ?, 0, 0.0, 0.0, 0.0)
                        """,
                        (strat, self.cfg.starting_bankroll_usd, self.cfg.starting_bankroll_usd, today, self.cfg.starting_bankroll_usd),
                    )
                    conn.execute(
                        "INSERT INTO equity_snapshots (strategy, equity_usd, cash_usd, open_value_usd, timestamp) VALUES (?, ?, ?, 0.0, ?)",
                        (strat, self.cfg.starting_bankroll_usd, self.cfg.starting_bankroll_usd, now),
                    )

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _compute_slippage_bps(self, trade_usd: float, liquidity_usd: float) -> int:
        # Realistic AMM constant-product impact: thick pools get much lower slippage
        if liquidity_usd <= 0:
            return self.cfg.risk.max_slippage_bps
        base = 15 if liquidity_usd >= 150_000 else (25 if liquidity_usd >= 50_000 else 45)
        impact = int((trade_usd / liquidity_usd) * 5_000)
        return min(self.cfg.risk.max_slippage_bps, max(base, base + impact))

    def _compute_swap_fee_usd(self, gross_usd: float, dex_id: str) -> tuple[float, int]:
        fee_bps = dex_swap_fee_bps(dex_id, self.cfg.risk)
        swap_fee = gross_usd * (fee_bps / 10_000.0)
        return round(swap_fee + self.cfg.risk.solana_network_fee_usd, 4), fee_bps

    @staticmethod
    def _is_cex_maker(mint: str, strategy: str) -> bool:
        return str(mint).startswith("CEX:") and strategy in CHAMPION_CEX_STRATEGIES

    def _compute_exec_costs(
        self,
        mint: str,
        strategy: str,
        gross_est_usd: float,
        market_price: float,
        liquidity_usd: float,
        dex_id: str,
        is_buy: bool,
    ) -> tuple[int, float, float]:
        """Return (slippage_bps, exec_price, fee_usd) for the active execution venue."""
        if self._is_cex_maker(mint, strategy):
            fee_usd = round(gross_est_usd * (CEX_MAKER_LEG_FEE_BPS / 10_000.0), 4)
            return CEX_MAKER_SLIPPAGE_BPS, market_price, fee_usd
        slippage_bps = self._compute_slippage_bps(gross_est_usd, liquidity_usd)
        exec_price = market_price * (1.0 + slippage_bps / 10_000.0 if is_buy else 1.0 - slippage_bps / 10_000.0)
        net_fee, _fee_bps = self._compute_swap_fee_usd(gross_est_usd, dex_id)
        return slippage_bps, exec_price, net_fee

    def _get_portfolio_state(self, conn: sqlite3.Connection, strategy: str) -> dict[str, Any]:
        p = dict(conn.execute("SELECT * FROM portfolios WHERE strategy=?", (strategy,)).fetchone())
        positions = [
            dict(r)
            for r in conn.execute("SELECT * FROM positions WHERE strategy=?", (strategy,)).fetchall()
        ]
        open_val = sum(float(pos["current_value_usd"]) for pos in positions)
        equity = float(p["cash_usd"]) + open_val

        # Daily rollover
        today = self._today_key()
        if p["day_key"] != today:
            p["day_key"] = today
            p["day_start_equity_usd"] = equity
            conn.execute(
                "UPDATE portfolios SET day_key=?, day_start_equity_usd=? WHERE strategy=?",
                (today, equity, strategy),
            )

        p["positions"] = positions
        p["open_value_usd"] = open_val
        p["equity_usd"] = equity
        p["daily_pnl_usd"] = equity - float(p["day_start_equity_usd"])
        return p

    def _execute_buy(
        self,
        conn: sqlite3.Connection,
        signal: StrategySignal,
        size_usd: float,
    ) -> dict[str, Any]:
        now = time.time()
        liq = signal.market.liquidity_usd
        slippage_bps, exec_price, net_fee = self._compute_exec_costs(
            signal.mint,
            signal.strategy,
            size_usd,
            signal.market.price_usd,
            liq,
            signal.market.dex_id,
            is_buy=True,
        )
        effective_spend = max(0.0, size_usd - net_fee)
        qty = effective_spend / exec_price if exec_price > 0 else 0.0

        # Double-check cash cannot ever go negative
        p = self._get_portfolio_state(conn, signal.strategy)
        if size_usd > p["cash_usd"] or qty <= 0:
            raise ValueError("Insufficient cash guard triggered at execution layer")

        new_cash = round(p["cash_usd"] - size_usd, 6)
        conn.execute(
            "UPDATE portfolios SET cash_usd=?, total_fees_usd=total_fees_usd+? WHERE strategy=?",
            (new_cash, net_fee, signal.strategy),
        )
        conn.execute(
            """
            INSERT INTO positions (
                strategy, mint, symbol, name, qty, entry_price, entry_value_usd,
                current_price, current_value_usd, peak_price, entry_ts, entry_reason, source, url,
                entry_liquidity_usd, peak_liquidity_usd, entry_volume_5m_usd, breakeven_locked, tp1_hit, dex_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
            """,
            (
                signal.strategy,
                signal.mint,
                signal.symbol,
                signal.name,
                qty,
                exec_price,
                size_usd,
                signal.market.price_usd,
                qty * signal.market.price_usd,
                max(exec_price, signal.market.price_usd),
                now,
                signal.reason,
                signal.source,
                signal.market.url,
                liq,
                liq,
                signal.market.volume_5m_usd,
                signal.market.dex_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO trades (
                strategy, mint, symbol, side, qty, price, gross_usd, fee_usd,
                slippage_bps, net_usd, realized_pnl_usd, reason, source, timestamp
            ) VALUES (?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                signal.strategy,
                signal.mint,
                signal.symbol,
                qty,
                exec_price,
                size_usd,
                net_fee,
                slippage_bps,
                effective_spend,
                signal.reason,
                signal.source,
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO token_cooldowns (strategy, mint, last_trade_ts)
            VALUES (?, ?, ?)
            ON CONFLICT(strategy, mint) DO UPDATE SET last_trade_ts=excluded.last_trade_ts
            """,
            (signal.strategy, signal.mint, now),
        )
        return {"symbol": signal.symbol, "size_usd": size_usd, "price": exec_price, "fee_usd": net_fee}

    def _execute_partial_sell(
        self,
        conn: sqlite3.Connection,
        pos: dict[str, Any],
        sell_fraction: float,
        market_price: float,
        liquidity_usd: float,
        reason: str,
        source: str,
    ) -> dict[str, Any]:
        """Scale out a portion of a winning position (e.g. 50% at TP1) and lock breakeven stop."""
        now = time.time()
        sell_fraction = max(0.1, min(0.9, sell_fraction))
        total_qty = float(pos["qty"])
        sell_qty = total_qty * sell_fraction
        rem_qty = total_qty - sell_qty
        entry_val_sold = float(pos["entry_value_usd"]) * sell_fraction
        entry_val_rem = float(pos["entry_value_usd"]) - entry_val_sold

        gross_est = sell_qty * market_price
        slippage_bps, exec_price, net_fee = self._compute_exec_costs(
            str(pos["mint"]),
            str(pos["strategy"]),
            gross_est,
            market_price,
            liquidity_usd,
            str(pos.get("dex_id") or ""),
            is_buy=False,
        )
        gross_usd = sell_qty * exec_price
        net_proceeds = max(0.0, gross_usd - net_fee)
        realized_pnl = net_proceeds - entry_val_sold

        p = conn.execute("SELECT * FROM portfolios WHERE strategy=?", (pos["strategy"],)).fetchone()
        new_cash = round(float(p["cash_usd"]) + net_proceeds, 6)
        conn.execute(
            """
            UPDATE portfolios
            SET cash_usd=?, realized_pnl_usd=realized_pnl_usd+?, total_fees_usd=total_fees_usd+?,
                consecutive_losses=0
            WHERE strategy=?
            """,
            (new_cash, realized_pnl, net_fee, pos["strategy"]),
        )
        conn.execute(
            """
            UPDATE positions
            SET qty=?, entry_value_usd=?, current_value_usd=?, breakeven_locked=1, tp1_hit=1
            WHERE id=?
            """,
            (rem_qty, entry_val_rem, rem_qty * market_price, pos["id"]),
        )
        conn.execute(
            """
            INSERT INTO trades (
                strategy, mint, symbol, side, qty, price, gross_usd, fee_usd,
                slippage_bps, net_usd, realized_pnl_usd, reason, source, timestamp
            ) VALUES (?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pos["strategy"],
                pos["mint"],
                pos["symbol"],
                sell_qty,
                exec_price,
                gross_usd,
                net_fee,
                slippage_bps,
                net_proceeds,
                realized_pnl,
                reason,
                source,
                now,
            ),
        )
        return {"symbol": pos["symbol"], "pnl_usd": round(realized_pnl, 4), "reason": reason}

    def _execute_sell(
        self,
        conn: sqlite3.Connection,
        pos: dict[str, Any],
        market_price: float,
        liquidity_usd: float,
        reason: str,
        source: str,
    ) -> dict[str, Any]:
        now = time.time()
        qty = float(pos["qty"])
        gross_est = qty * market_price
        slippage_bps, exec_price, net_fee = self._compute_exec_costs(
            str(pos["mint"]),
            str(pos["strategy"]),
            gross_est,
            market_price,
            liquidity_usd,
            str(pos.get("dex_id") or ""),
            is_buy=False,
        )
        gross_usd = qty * exec_price
        net_proceeds = max(0.0, gross_usd - net_fee)
        realized_pnl = net_proceeds - float(pos["entry_value_usd"])

        p = conn.execute("SELECT * FROM portfolios WHERE strategy=?", (pos["strategy"],)).fetchone()
        new_cash = round(float(p["cash_usd"]) + net_proceeds, 6)
        consec_losses = int(p["consecutive_losses"])
        last_loss_ts = float(p["last_loss_ts"])
        if realized_pnl < 0:
            consec_losses += 1
            last_loss_ts = now
        else:
            consec_losses = 0

        conn.execute(
            """
            UPDATE portfolios
            SET cash_usd=?, realized_pnl_usd=realized_pnl_usd+?, total_fees_usd=total_fees_usd+?,
                consecutive_losses=?, last_loss_ts=?
            WHERE strategy=?
            """,
            (new_cash, realized_pnl, net_fee, consec_losses, last_loss_ts, pos["strategy"]),
        )
        conn.execute("DELETE FROM positions WHERE id=?", (pos["id"],))
        conn.execute(
            """
            INSERT INTO trades (
                strategy, mint, symbol, side, qty, price, gross_usd, fee_usd,
                slippage_bps, net_usd, realized_pnl_usd, reason, source, timestamp
            ) VALUES (?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pos["strategy"],
                pos["mint"],
                pos["symbol"],
                qty,
                exec_price,
                gross_usd,
                net_fee,
                slippage_bps,
                net_proceeds,
                realized_pnl,
                reason,
                source,
                now,
            ),
        )
        # Asymmetric cooldowns: 24h rug blacklist, 3h stop-loss lockout, 1h standard
        if "LIQUIDITY_DROP" in reason:
            cd_secs = self.cfg.risk.rug_blacklist_seconds
        elif "STOP_LOSS" in reason:
            cd_secs = self.cfg.risk.stop_loss_cooldown_seconds
        else:
            cd_secs = self.cfg.risk.token_cooldown_seconds

        conn.execute(
            """
            INSERT INTO token_cooldowns (strategy, mint, last_trade_ts, cooldown_seconds)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(strategy, mint) DO UPDATE SET last_trade_ts=excluded.last_trade_ts, cooldown_seconds=excluded.cooldown_seconds
            """,
            (pos["strategy"], pos["mint"], now, cd_secs),
        )
        return {"symbol": pos["symbol"], "pnl_usd": round(realized_pnl, 4), "reason": reason}

    def _record_blocked(
        self,
        conn: sqlite3.Connection,
        strategy: str,
        mint: str,
        symbol: str,
        reason: str,
        source: str,
        is_injection: bool = False,
    ) -> None:
        conn.execute(
            """
            INSERT INTO blocked_events (strategy, mint, symbol, reason, source, is_injection, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (strategy, mint, symbol, reason[:300], source[:80], 1 if is_injection else 0, time.time()),
        )

    def _record_injection_alert(self, conn: sqlite3.Connection, alert: dict[str, Any]) -> None:
        conn.execute(
            """
            INSERT INTO injection_alerts (strategy, mint, symbol, score, flags_json, blocked, preview, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert["strategy"],
                alert["mint"],
                alert["symbol"],
                int(alert["score"]),
                json.dumps(alert.get("flags") or []),
                1 if alert.get("blocked") else 0,
                str(alert.get("preview") or "")[:240],
                float(alert.get("timestamp") or time.time()),
            ),
        )

    async def run_exit_monitor(self) -> int:
        """Fast lightweight exit-only monitor (runs every ~8s) to cut stop-loss gap risk."""
        if self._lock.locked():
            return 0
        async with self._lock:
            return await self._mark_to_market_and_exits(set())

    async def _mark_to_market_and_exits(
        self,
        smart_sell_mints: set[str],
        signal_exit_mints: dict[str, set[str]] | None = None,
    ) -> int:
        signal_exit_mints = signal_exit_mints or {}
        with self._conn() as conn:
            positions = [dict(r) for r in conn.execute("SELECT * FROM positions").fetchall()]
        if not positions:
            return 0

        mints = list({p["mint"] for p in positions if not str(p["mint"]).startswith("CEX:")})
        cex_symbols = list({str(p["symbol"]).upper() for p in positions if str(p["mint"]).startswith("CEX:")})
        preferred_pairs: dict[str, str] = {}
        for p in positions:
            if str(p["mint"]).startswith("CEX:"):
                continue
            url = str(p.get("url") or "").rstrip("/")
            if "/solana/" in url:
                pair_id = url.rsplit("/", 1)[-1]
                if pair_id and pair_id != p["mint"]:
                    preferred_pairs[p["mint"]] = pair_id
        if mints:
            market_map = (
                await self.market.fetch_tokens_market_data(mints, preferred_pairs=preferred_pairs)
                if preferred_pairs
                else await self.market.fetch_tokens_market_data(mints)
            )
        else:
            market_map = {}
        cex_live_prices: dict[str, float] = {}
        if cex_symbols and hasattr(self.cex_feed, "fetch_live_prices"):
            cex_live_prices = await self.cex_feed.fetch_live_prices(cex_symbols)
        now = time.time()
        rc = self.cfg.risk
        actions = 0

        with self._conn() as conn:
            for pos in positions:
                is_cex = str(pos["mint"]).startswith("CEX:")
                if is_cex:
                    mkt = None
                    sym_u = str(pos["symbol"]).upper()
                    live_px = float(cex_live_prices.get(sym_u) or 0.0)
                    cex_px = live_px if live_px > 0 else self.cex_feed.latest_price(str(pos["symbol"]))
                    price = cex_px if cex_px > 0 else float(pos["current_price"])
                    liq = 5_000_000.0
                else:
                    mkt = market_map.get(pos["mint"])
                    price = mkt.price_usd if mkt and mkt.price_usd > 0 else float(pos["current_price"])
                    liq = mkt.liquidity_usd if mkt and mkt.liquidity_usd > 0 else float(pos.get("peak_liquidity_usd") or 15_000.0)
                peak = max(float(pos["peak_price"]), price)
                peak_liq = max(float(pos.get("peak_liquidity_usd") or 0.0), liq)
                entry_vol5 = float(pos.get("entry_volume_5m_usd") or 0.0)
                breakeven_locked = bool(pos.get("breakeven_locked", 0))
                tp1_hit = bool(pos.get("tp1_hit", 0))
                curr_val = float(pos["qty"]) * price

                entry_price = float(pos["entry_price"])
                pnl_pct = (price - entry_price) / entry_price if entry_price > 0 else 0.0
                peak_pnl_pct = (peak - entry_price) / entry_price if entry_price > 0 else 0.0
                drawdown_from_peak = (peak - price) / peak if peak > 0 else 0.0
                liq_drop_pct = ((peak_liq - liq) / peak_liq) if peak_liq > 0 else 0.0
                age_min = (now - float(pos["entry_ts"])) / 60.0

                # Automatically arm breakeven stop lock once +22% reached
                if not breakeven_locked and peak_pnl_pct >= rc.breakeven_activation_pct:
                    breakeven_locked = True

                conn.execute(
                    """
                    UPDATE positions
                    SET current_price=?, current_value_usd=?, peak_price=?, peak_liquidity_usd=?, breakeven_locked=?
                    WHERE id=?
                    """,
                    (price, curr_val, peak, peak_liq, 1 if breakeven_locked else 0, pos["id"]),
                )

                # 1. Emergency Liquidity-Drop / Rug Guard (highest priority)
                if peak_liq >= 10_000.0 and mkt is not None and liq_drop_pct >= rc.liquidity_drop_exit_pct:
                    self._execute_sell(
                        conn,
                        pos,
                        price,
                        liq,
                        f"LIQUIDITY_DROP_EXIT (LP -{liq_drop_pct*100:.1f}%, {pnl_pct*100:+.1f}%)",
                        "rug_guard",
                    )
                    actions += 1
                    continue

                # 2. Partial Take-Profit TP1 (sell 50% at +40%, keep 50% moonbag with breakeven stop)
                if not tp1_hit and pnl_pct >= rc.partial_tp1_pct:
                    self._execute_partial_sell(
                        conn,
                        pos,
                        rc.partial_tp1_sell_fraction,
                        price,
                        liq,
                        f"PARTIAL_TP1 (+{pnl_pct*100:.1f}%, sold {int(rc.partial_tp1_sell_fraction*100)}%)",
                        "exit_guardrail",
                    )
                    actions += 1
                    continue

                # 3. Full exit checks (Arena v8 validated 4h/1h exits)
                is_swing = pos["strategy"] in SWING_STRATEGIES
                exit_reason = ""
                if is_swing:
                    if pos["strategy"] == "scalp_5m_lab":
                        if pnl_pct <= -0.010:
                            exit_reason = f"SCALP_SL ({pnl_pct*100:.2f}%)"
                        elif pnl_pct >= 0.012:
                            exit_reason = f"SCALP_TP ({pnl_pct*100:+.2f}%)"
                        elif age_min >= 60.0:
                            exit_reason = f"SCALP_TIME_60M ({pnl_pct*100:+.2f}%)"
                    else:
                        sl_thresh = -0.10 if pos["strategy"] == "nfi_bull_1h" else -0.12
                        max_h_min = (
                            2160 if pos["strategy"] == "crash_bounce_1h"
                            else 2880 if pos["strategy"] == "nfi_bull_1h"
                            else 5760 if pos["strategy"] == "rsi_swing_4h"
                            else 14400
                        )
                        if pnl_pct <= sl_thresh:
                            exit_reason = f"STOP_LOSS ({pnl_pct*100:.1f}%)"
                        elif pos["strategy"] == "donch_kc_4h" and peak_pnl_pct >= 0.12 and drawdown_from_peak >= 0.08:
                            exit_reason = f"CHANDELIER_TRAIL (peak +{peak_pnl_pct*100:.1f}%, {pnl_pct*100:+.1f}%)"
                        elif pos["strategy"] == "nfi_bull_1h" and peak_pnl_pct >= 0.04 and drawdown_from_peak >= 0.03:
                            exit_reason = f"NFI_TRAIL (peak +{peak_pnl_pct*100:.1f}%, {pnl_pct*100:+.1f}%)"
                        elif pos["mint"] in signal_exit_mints.get(pos["strategy"], set()):
                            tag_map = {
                                "donch_kc_4h": "DONCH_EXIT",
                                "rsi_swing_4h": "RSI_4H_EXIT",
                                "nfi_bull_1h": "NFI_EXIT",
                                "crash_bounce_1h": "CRASH_BOUNCE_EXIT",
                            }
                            exit_reason = f"{tag_map.get(pos['strategy'], 'SWING_EXIT')} ({pnl_pct*100:+.1f}%)"
                        elif age_min >= max_h_min:
                            exit_reason = f"TIME_STOP ({age_min/60.0:.1f}h held, {pnl_pct*100:+.1f}%)"
                elif pnl_pct <= -rc.stop_loss_pct:
                    exit_reason = f"STOP_LOSS ({pnl_pct*100:.1f}%)"
                elif breakeven_locked and pnl_pct <= rc.breakeven_buffer_pct:
                    exit_reason = f"BREAKEVEN_STOP (locked +{rc.breakeven_buffer_pct*100:.0f}%, exit {pnl_pct*100:+.1f}%)"
                elif pnl_pct >= rc.take_profit_pct:
                    exit_reason = f"TAKE_PROFIT_2X (+{pnl_pct*100:.1f}%)"
                elif (
                    peak_pnl_pct >= rc.trailing_stop_activation_pct
                    and drawdown_from_peak >= rc.trailing_stop_distance_pct
                ):
                    exit_reason = (
                        f"TRAILING_STOP (peak +{peak_pnl_pct*100:.1f}%, "
                        f"exit {pnl_pct*100:+.1f}%)"
                    )
                elif (
                    age_min >= rc.stall_exit_minutes
                    and pnl_pct < rc.stall_max_pnl_pct
                    and mkt is not None
                    and entry_vol5 > 0
                    and (mkt.volume_5m_usd / entry_vol5) <= rc.stall_volume_decay_ratio
                ):
                    exit_reason = f"STALL_EXIT ({age_min:.0f}m flat, vol decayed, {pnl_pct*100:+.1f}%)"
                elif age_min >= rc.max_hold_minutes:
                    exit_reason = f"TIME_STOP ({age_min:.0f}m held, {pnl_pct*100:+.1f}%)"
                elif (
                    pos["strategy"] == "smart_money"
                    and pos["mint"] in smart_sell_mints
                    and age_min >= rc.smart_exit_min_hold_minutes
                    and (pnl_pct >= rc.smart_exit_min_pnl_pct or pnl_pct <= -0.08)
                ):
                    exit_reason = f"SMART_WALLET_EXIT ({pnl_pct*100:+.1f}%)"

                if exit_reason:
                    # Guard against single-tick corrupt DEX quotes (e.g. -99% spike while LP intact)
                    is_extreme_sl = (
                        "STOP_LOSS" in exit_reason
                        and pnl_pct <= -0.45
                        and liq >= 50_000.0
                        and liq_drop_pct < rc.liquidity_drop_exit_pct
                    )
                    if is_extreme_sl:
                        ticks = self._sl_outlier_ticks.get(pos["id"], 0) + 1
                        self._sl_outlier_ticks[pos["id"]] = ticks
                        if ticks < 2:
                            continue
                    self._sl_outlier_ticks.pop(pos["id"], None)
                    self._execute_sell(conn, pos, price, liq, exit_reason, "exit_guardrail")
                    actions += 1
                else:
                    self._sl_outlier_ticks.pop(pos["id"], None)
        return actions

    async def _process_buy_signal(self, signal: StrategySignal) -> None:
        if self.strategy_paused.get(signal.strategy, False):
            return
        now = time.time()
        # Skip mints that recently failed hard on-chain RugCheck safety checks (6h TTL)
        # so we don't spam RugCheck API or duplicate blocked_events every 35s cycle.
        if self._rug_reject_cache.get(signal.mint, 0.0) > now:
            return
        if self._transient_reject_cache.get((signal.strategy, signal.mint), 0.0) > now:
            return
        if len(self._rug_reject_cache) > 200:
            self._rug_reject_cache = {m: exp for m, exp in self._rug_reject_cache.items() if exp > now}
        if len(self._transient_reject_cache) > 400:
            self._transient_reject_cache = {k: exp for k, exp in self._transient_reject_cache.items() if exp > now}
        with self._conn() as conn:
            p_check = self._get_portfolio_state(conn, signal.strategy)
            # Don't re-log ALREADY_OPEN spam every 35s cycle for tokens we already hold
            if any(pos["mint"] == signal.mint for pos in p_check["positions"]):
                return
            # Don't spam BLOCKED_MAX_POSITIONS or RugCheck when all strategy slots are already full
            if len(p_check["positions"]) >= self.cfg.risk.max_open_positions:
                return
            # Portfolio-level duplicate-mint cap across strategies to avoid 2x-3x correlated exposure
            holders = conn.execute(
                "SELECT COUNT(DISTINCT strategy) AS cnt FROM positions WHERE mint=?",
                (signal.mint,),
            ).fetchone()
            if signal.strategy in CHAMPION_CEX_STRATEGIES:
                hl_ctx = self.hl_feed.get_ctx(signal.symbol)
                if hl_ctx:
                    signal.metadata["hl_funding_1h"] = hl_ctx["funding_rate_1h"]
                    signal.metadata["hl_funding_apr_pct"] = hl_ctx["funding_apr_pct"]
                    signal.metadata["hl_oi_usd"] = hl_ctx["open_interest_usd"]
            if holders and int(holders["cnt"]) >= self.cfg.risk.max_strategies_per_mint:
                return
        if str(signal.mint).startswith("CEX:") and signal.strategy in CHAMPION_CEX_STRATEGIES:
            rug_report = RugCheckReport(
                mint=signal.mint,
                available=True,
                score=0,
                risk_level="CEX_LISTED",
                mint_authority_active=False,
                freeze_authority_active=False,
                top10_holders_pct=0.0,
                single_holder_pct=0.0,
                lp_locked_pct=100.0,
                risks=[],
            )
        else:
            rug_report = await self.market.fetch_rugcheck(signal.mint)
        with self._conn() as conn:
            p = self._get_portfolio_state(conn, signal.strategy)
            if any(pos["mint"] == signal.mint for pos in p["positions"]):
                return
            cd_row = conn.execute(
                "SELECT last_trade_ts, cooldown_seconds FROM token_cooldowns WHERE strategy=? AND mint=?",
                (signal.strategy, signal.mint),
            ).fetchone()
            last_trade_ts = float(cd_row["last_trade_ts"]) if cd_row else None
            cd_override = int(cd_row["cooldown_seconds"]) if cd_row and cd_row["cooldown_seconds"] else None

            decision = self.guardrails.evaluate_buy(
                signal=signal,
                equity_usd=p["equity_usd"],
                cash_usd=p["cash_usd"],
                open_positions=p["positions"],
                daily_pnl_usd=p["daily_pnl_usd"],
                day_start_equity_usd=p["day_start_equity_usd"],
                consecutive_losses=int(p["consecutive_losses"]),
                last_loss_ts=float(p["last_loss_ts"]),
                last_token_trade_ts=last_trade_ts,
                rug_report=rug_report,
                kill_switch_active=self.global_kill_switch,
                token_cooldown_override_seconds=cd_override,
                regime_size_mult=float(self.sol_regime.get("size_mult", 1.0)),
            )

            if decision.approved:
                self._execute_buy(conn, signal, decision.adjusted_size_usd)
            else:
                reason_str = " | ".join(decision.reasons[:3])
                hard_rug_tags = (
                    "BLOCKED_RUG_SCORE",
                    "BLOCKED_TOP10_CONCENTRATION",
                    "BLOCKED_SINGLE_WHALE",
                    "BLOCKED_MINT_AUTHORITY",
                    "BLOCKED_FREEZE_AUTHORITY",
                    "BLOCKED_RUGCHECK_RISK_LABEL",
                )
                if any(tag in reason_str for tag in hard_rug_tags):
                    self._rug_reject_cache[signal.mint] = now + 21600.0  # 6h negative cache
                elif any(
                    tag in reason_str
                    for tag in (
                        "BLOCKED_LOW_VOLUME_5M",
                        "BLOCKED_LOW_VOLUME_1H",
                        "BLOCKED_COOLDOWN",
                    )
                ):
                    self._transient_reject_cache[(signal.strategy, signal.mint)] = now + 600.0  # 10m dedup cache
                is_inj = not decision.checks.get("injection_shield_pass", True)
                self._record_blocked(
                    conn,
                    signal.strategy,
                    signal.mint,
                    signal.symbol,
                    reason_str,
                    signal.source,
                    is_injection=is_inj,
                )

    async def run_cycle(self) -> dict[str, Any]:
        if self._lock.locked():
            return {"status": "busy"}
        async with self._lock:
            t0 = time.monotonic()
            self.last_error = ""
            try:
                self.sol_regime = await self.market.fetch_sol_regime()
                await self.hl_feed.ensure_fresh()
                social_task = self.rival_strategy.scan()
                smart_task = self.smart_strategy.scan()
                breakout_task = self.breakout_strategy.scan()
                pullback_task = self.pullback_strategy.scan()
                crash_task = self.crash_strategy.scan()
                scalp_task = self.scalp_strategy.scan()
                (
                    (rival_signals, inj_alerts),
                    (smart_signals, _wallet_evts),
                    (breakout_signals, sqz_alerts),
                    (pullback_signals, pb_alerts),
                    (crash_signals, cb_alerts),
                    (scalp_signals, sc_alerts),
                ) = await asyncio.gather(
                    social_task, smart_task, breakout_task, pullback_task, crash_task, scalp_task
                )
                all_inj_alerts = inj_alerts + sqz_alerts + pb_alerts + cb_alerts + sc_alerts

                smart_sell_mints = {s.mint for s in smart_signals if s.side == "SELL"}
                signal_exit_mints = {
                    "donch_kc_4h": {s.mint for s in rival_signals if s.side == "SELL"},
                    "rsi_swing_4h": {s.mint for s in breakout_signals if s.side == "SELL"},
                    "nfi_bull_1h": {s.mint for s in pullback_signals if s.side == "SELL"},
                    "crash_bounce_1h": {s.mint for s in crash_signals if s.side == "SELL"},
                }
                await self._mark_to_market_and_exits(smart_sell_mints, signal_exit_mints)

                if all_inj_alerts:
                    with self._conn() as conn:
                        for al in all_inj_alerts:
                            self._record_injection_alert(conn, al)

                # Evaluate BUY signals through identical hard guardrails
                if not self.global_kill_switch:
                    for sig in rival_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)
                    for sig in smart_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)
                    for sig in breakout_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)
                    for sig in pullback_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)
                    for sig in crash_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)
                    for sig in scalp_signals:
                        if sig.side == "BUY":
                            await self._process_buy_signal(sig)

                # Save equity snapshots for all strategies
                now = time.time()
                with self._conn() as conn:
                    for strat in STRATEGIES:
                        p = self._get_portfolio_state(conn, strat)
                        conn.execute(
                            "INSERT INTO equity_snapshots (strategy, equity_usd, cash_usd, open_value_usd, timestamp) VALUES (?, ?, ?, ?, ?)",
                            (strat, round(p["equity_usd"], 4), round(p["cash_usd"], 4), round(p["open_value_usd"], 4), now),
                        )

                self.cycle_count += 1
                self.last_cycle_ts = now
                self.last_cycle_duration_ms = int((time.monotonic() - t0) * 1000)
                return {
                    "status": "ok",
                    "cycle": self.cycle_count,
                    "donch_kc_4h_signals": len([s for s in rival_signals if s.side == "BUY"]),
                    "rsi_swing_4h_signals": len([s for s in breakout_signals if s.side == "BUY"]),
                    "nfi_bull_1h_signals": len([s for s in pullback_signals if s.side == "BUY"]),
                    "crash_bounce_1h_signals": len([s for s in crash_signals if s.side == "BUY"]),
                    "smart_signals": len(smart_signals),
                    "macro_regime_v8": self.cex_feed.sol_regime,
                    "duration_ms": self.last_cycle_duration_ms,
                }
            except Exception as exc:
                self.last_error = str(exc)[:240]
                return {"status": "error", "error": self.last_error}

    def reset_arena(self) -> dict[str, Any]:
        """Reset both strategies cleanly to starting bankroll ($100 each) for a new test round."""
        now = time.time()
        today = self._today_key()
        with self._conn() as conn:
            conn.executescript(
                """
                DELETE FROM positions;
                DELETE FROM trades;
                DELETE FROM equity_snapshots;
                DELETE FROM blocked_events;
                DELETE FROM injection_alerts;
                DELETE FROM token_cooldowns;
                DELETE FROM portfolios;
                """
            )
            for strat in STRATEGIES:
                conn.execute(
                    """
                    INSERT INTO portfolios (
                        strategy, cash_usd, starting_bankroll_usd, day_key,
                        day_start_equity_usd, consecutive_losses, last_loss_ts,
                        realized_pnl_usd, total_fees_usd
                    ) VALUES (?, ?, ?, ?, ?, 0, 0.0, 0.0, 0.0)
                    """,
                    (strat, self.cfg.starting_bankroll_usd, self.cfg.starting_bankroll_usd, today, self.cfg.starting_bankroll_usd),
                )
                conn.execute(
                    "INSERT INTO equity_snapshots (strategy, equity_usd, cash_usd, open_value_usd, timestamp) VALUES (?, ?, ?, 0.0, ?)",
                    (strat, self.cfg.starting_bankroll_usd, self.cfg.starting_bankroll_usd, now),
                )
        self.global_kill_switch = False
        self.strategy_paused = {s: False for s in STRATEGIES}
        self.cycle_count = 0
        self.last_error = ""
        return {"status": "reset", "starting_bankroll_usd": self.cfg.starting_bankroll_usd}

    def close_all_positions(self, strategy: str | None = None) -> int:
        with self._conn() as conn:
            if strategy:
                rows = conn.execute("SELECT * FROM positions WHERE strategy=?", (strategy,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM positions").fetchall()
            count = 0
            for r in rows:
                pos = dict(r)
                self._execute_sell(
                    conn,
                    pos,
                    float(pos["current_price"]),
                    25_000.0,
                    "MANUAL_KILL_CLOSE",
                    "user_kill_switch",
                )
                count += 1
            return count

    def get_snapshot(self) -> dict[str, Any]:
        with self._conn() as conn:
            strategies_out: dict[str, Any] = {}
            for strat in STRATEGIES:
                p = self._get_portfolio_state(conn, strat)
                sells = conn.execute(
                    "SELECT realized_pnl_usd FROM trades WHERE strategy=? AND side='SELL'",
                    (strat,),
                ).fetchall()
                pnl_list = [float(r["realized_pnl_usd"] or 0.0) for r in sells]
                win_pnls = [x for x in pnl_list if x > 0]
                loss_pnls = [abs(x) for x in pnl_list if x <= 0]
                wins = len(win_pnls)
                total_closed = len(pnl_list)
                win_rate = round((wins / total_closed) * 100.0, 1) if total_closed else 0.0
                gross_win = sum(win_pnls)
                gross_loss = sum(loss_pnls)
                avg_win = round(gross_win / len(win_pnls), 2) if win_pnls else 0.0
                avg_loss = round(gross_loss / len(loss_pnls), 2) if loss_pnls else 0.0
                profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
                reward_risk = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0
                expectancy_usd = round(sum(pnl_list) / total_closed, 3) if total_closed else 0.0

                snaps = conn.execute(
                    "SELECT equity_usd, timestamp FROM equity_snapshots WHERE strategy=? ORDER BY id DESC LIMIT 120",
                    (strat,),
                ).fetchall()
                snaps = list(reversed(snaps))
                peak = 0.0
                max_dd = 0.0
                for s in snaps:
                    eq = float(s["equity_usd"])
                    peak = max(peak, eq)
                    if peak > 0:
                        max_dd = max(max_dd, (peak - eq) / peak * 100.0)

                blocked_cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM blocked_events WHERE strategy=? AND reason NOT LIKE 'BLOCKED_MAX_POSITIONS%'",
                    (strat,),
                ).fetchone()["c"]
                inj_cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM blocked_events WHERE strategy=? AND is_injection=1",
                    (strat,),
                ).fetchone()["c"]

                # Shadow Limit/Maker cost ledger (0.30% RT = 10 bps fee + 5 bps slip, $0 gas per leg)
                # Lets us measure real live savings vs 0.90% RT AMM market swaps side by side.
                all_legs = conn.execute(
                    "SELECT gross_usd, fee_usd, slippage_bps FROM trades WHERE strategy=?",
                    (strat,),
                ).fetchall()
                actual_cost_usd = sum(
                    float(t["fee_usd"] or 0.0) + float(t["gross_usd"] or 0.0) * (float(t["slippage_bps"] or 0) / 10_000.0)
                    for t in all_legs
                )
                limit_cost_usd = sum(float(t["gross_usd"] or 0.0) * 0.0015 for t in all_legs)
                fee_saved_usd = max(0.0, actual_cost_usd - limit_cost_usd) if strat in CHAMPION_CEX_STRATEGIES else 0.0
                limit_shadow_equity = round(float(p["equity_usd"]) + fee_saved_usd, 2)

                strategies_out[strat] = {
                    "strategy": strat,
                    "paused": self.strategy_paused.get(strat, False),
                    "starting_bankroll_usd": round(float(p["starting_bankroll_usd"]), 2),
                    "equity_usd": round(float(p["equity_usd"]), 2),
                    "limit_shadow_equity_usd": limit_shadow_equity,
                    "limit_fee_saved_usd": round(fee_saved_usd, 2),
                    "cash_usd": round(float(p["cash_usd"]), 2),
                    "open_value_usd": round(float(p["open_value_usd"]), 2),
                    "exposure_pct": round((p["open_value_usd"] / max(p["equity_usd"], 0.01)) * 100.0, 1),
                    "total_pnl_usd": round(float(p["equity_usd"] - p["starting_bankroll_usd"]), 2),
                    "total_pnl_pct": round(((p["equity_usd"] - p["starting_bankroll_usd"]) / max(p["starting_bankroll_usd"], 0.01)) * 100.0, 2),
                    "realized_pnl_usd": round(float(p["realized_pnl_usd"]), 2),
                    "daily_pnl_usd": round(float(p["daily_pnl_usd"]), 2),
                    "total_fees_usd": round(float(p["total_fees_usd"]), 2),
                    "consecutive_losses": int(p["consecutive_losses"]),
                    "open_positions_count": len(p["positions"]),
                    "closed_trades": total_closed,
                    "win_rate_pct": win_rate,
                    "profit_factor": profit_factor,
                    "expectancy_usd": expectancy_usd,
                    "avg_win_usd": avg_win,
                    "avg_loss_usd": avg_loss,
                    "reward_risk": reward_risk,
                    "max_drawdown_pct": round(max_dd, 2),
                    "blocked_count": blocked_cnt,
                    "injection_blocks": inj_cnt,
                    "equity_curve": [
                        {"t": float(s["timestamp"]), "v": round(float(s["equity_usd"]), 2)} for s in snaps
                    ],
                }

            positions = [dict(r) for r in conn.execute("SELECT * FROM positions ORDER BY entry_ts DESC").fetchall()]
            trades = [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 40").fetchall()]
            blocked = [dict(r) for r in conn.execute("SELECT * FROM blocked_events ORDER BY id DESC LIMIT 40").fetchall()]
            injections = [
                {
                    **dict(r),
                    "flags": json.loads(r["flags_json"] or "[]"),
                }
                for r in conn.execute("SELECT * FROM injection_alerts ORDER BY id DESC LIMIT 25").fetchall()
            ]

        return {
            "engine": {
                "running": self.running,
                "global_kill_switch": self.global_kill_switch,
                "cycle_count": self.cycle_count,
                "last_cycle_ts": self.last_cycle_ts,
                "last_cycle_duration_ms": self.last_cycle_duration_ms,
                "poll_interval_seconds": self.cfg.poll_interval_seconds,
                "fast_exit_interval_seconds": self.cfg.fast_exit_interval_seconds,
                "sol_regime": self.sol_regime,
                "macro_regime_v8": self.cex_feed.sol_regime,
                "last_error": self.last_error,
            },
            "guardrails": {
                "max_position_pct": self.cfg.risk.max_position_pct * 100,
                "max_portfolio_exposure_pct": self.cfg.risk.max_portfolio_exposure_pct * 100,
                "max_open_positions": self.cfg.risk.max_open_positions,
                "daily_loss_limit_pct": self.cfg.risk.daily_loss_limit_pct * 100,
                "stop_loss_pct": self.cfg.risk.stop_loss_pct * 100,
                "breakeven_activation_pct": self.cfg.risk.breakeven_activation_pct * 100,
                "breakeven_buffer_pct": self.cfg.risk.breakeven_buffer_pct * 100,
                "partial_tp1_pct": self.cfg.risk.partial_tp1_pct * 100,
                "take_profit_pct": self.cfg.risk.take_profit_pct * 100,
                "trailing_stop_activation_pct": self.cfg.risk.trailing_stop_activation_pct * 100,
                "trailing_stop_distance_pct": self.cfg.risk.trailing_stop_distance_pct * 100,
                "liquidity_drop_exit_pct": self.cfg.risk.liquidity_drop_exit_pct * 100,
                "stall_exit_minutes": self.cfg.risk.stall_exit_minutes,
                "min_liquidity_usd": self.cfg.risk.min_liquidity_usd,
                "max_rugcheck_score": self.cfg.risk.max_rugcheck_score,
                "swap_fee_bps": self.cfg.risk.swap_fee_bps,
                "max_slippage_bps": self.cfg.risk.max_slippage_bps,
            },
            "feeds": {
                **self.market.health,
                "cex_ohlcv_feed": self.cex_feed.health,
                "hyperliquid_oi_funding": self.hl_feed.health,
                **self.rival_strategy.health,
                **self.breakout_strategy.health,
                **self.pullback_strategy.health,
                **self.crash_strategy.health,
                **self.scalp_strategy.health,
                **self.smart_strategy.health,
            },
            "strategies": strategies_out,
            "positions": positions,
            "trades": trades,
            "blocked_events": blocked,
            "injection_alerts": injections,
            "wallets": self.smart_strategy.load_wallets(),
            "recent_wallet_events": self.smart_strategy.recent_wallet_events[:15],
        }

    async def close(self) -> None:
        await self.rival_strategy.close()
        await self.breakout_strategy.close()
        await self.pullback_strategy.close()
        await self.cex_feed.close()
        await self.smart_strategy.close()
        await self.market.close()
