"""Isolated Paper-Trading Engine for MajorArena (/major).

Completely separate from MemeArena's `paper_trading.db` and `PaperTradingEngine`:
  - Uses `data/major_arena.db` (persisted as `major_arena.db.gz` on GitHub `state` branch)
  - Supports BOTH `LONG` (spot/perp) and `SHORT` (perp) positions
  - Tracks realistic CEX Maker (`0.10%` RT) AND Shadow Taker (`0.20%` RT) equity
  - Zero overlap with meme-coin strategies or routes
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from src.config import DATA_DIR
from src.strategies.major_feed import MajorMarketFeed
from src.strategies.major_strategies import (
    MAJOR_STRATEGY_META,
    MajorSignal,
    evaluate_major_signals,
)

MAJOR_DB_PATH = DATA_DIR / "major_arena.db"
MAJOR_REMOTE_STATE = "major_arena.db.gz"
STARTING_BANKROLL = 100.0
MAX_POSITION_PCT = 0.12         # $12 per slot on $100 (matches Lab v2 backtest)
MAX_EXPOSURE_PCT = 0.48         # up to 4 concurrent slots per strategy
MAX_OPEN_POSITIONS = 4
MAKER_LEG_FEE = 0.0005          # 5 bps/leg = 0.10% round-trip
TAKER_LEG_FEE = 0.0010          # 10 bps/leg = 0.20% round-trip (shadow comparison)
SL_COOLDOWN_SEC = 10800.0       # 3h lockout per symbol after stop-loss
DAILY_LOSS_LIMIT_PCT = 0.10     # -10% daily equity stop


class MajorArenaEngine:
    def __init__(self, db_path: Path = MAJOR_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.feed = MajorMarketFeed()
        self.strategies = list(MAJOR_STRATEGY_META.keys())
        self.running = True
        self.strategy_paused: dict[str, bool] = {s: False for s in self.strategies}
        self.cycle_count = 0
        self.last_cycle_ts = 0.0
        self.last_error = ""
        self._lock = asyncio.Lock()
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._daily_start_eq: dict[str, float] = {s: STARTING_BANKROLL for s in self.strategies}
        self._daily_key = ""
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS portfolios (
                strategy TEXT PRIMARY KEY,
                cash_usd REAL NOT NULL,
                starting_usd REAL NOT NULL,
                taker_fee_delta_usd REAL NOT NULL DEFAULT 0.0,
                created_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                units REAL NOT NULL,
                entry_price REAL NOT NULL,
                entry_usd REAL NOT NULL,
                entry_fee_usd REAL NOT NULL,
                stop_price REAL NOT NULL,
                entry_ts REAL NOT NULL,
                entry_regime TEXT NOT NULL,
                reason TEXT NOT NULL,
                UNIQUE(strategy, symbol)
            );
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                entry_usd REAL NOT NULL,
                gross_pnl_usd REAL NOT NULL,
                fee_usd REAL NOT NULL,
                net_pnl_usd REAL NOT NULL,
                ret_pct REAL NOT NULL,
                entry_ts REAL NOT NULL,
                exit_ts REAL NOT NULL,
                hold_hours REAL NOT NULL,
                exit_reason TEXT NOT NULL,
                regime TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS equity_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                strategy TEXT NOT NULL,
                equity_usd REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                strategy TEXT NOT NULL,
                symbol TEXT NOT NULL,
                kind TEXT NOT NULL,
                detail TEXT NOT NULL
            );
            """
        )
        now = time.time()
        for s in self.strategies:
            cur.execute(
                "INSERT OR IGNORE INTO portfolios (strategy, cash_usd, starting_usd, taker_fee_delta_usd, created_ts) VALUES (?, ?, ?, 0.0, ?)",
                (s, STARTING_BANKROLL, STARTING_BANKROLL, now),
            )
        self._conn.commit()

    async def close(self) -> None:
        await self.feed.close()
        self._conn.close()

    def _log_event(self, strategy: str, symbol: str, kind: str, detail: str) -> None:
        self._conn.execute(
            "INSERT INTO events (ts, strategy, symbol, kind, detail) VALUES (?, ?, ?, ?, ?)",
            (time.time(), strategy, symbol, kind, detail[:240]),
        )

    def _portfolio_row(self, strategy: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM portfolios WHERE strategy=?", (strategy,)).fetchone()
        assert row is not None
        return row

    def _open_positions(self, strategy: str) -> list[sqlite3.Row]:
        return list(self._conn.execute("SELECT * FROM positions WHERE strategy=? ORDER BY entry_ts ASC", (strategy,)).fetchall())

    def _position_value(self, pos: sqlite3.Row, price: float) -> float:
        entry_usd = float(pos["entry_usd"])
        entry_px = float(pos["entry_price"])
        if entry_px <= 0 or price <= 0:
            return entry_usd
        ret = (price - entry_px) / entry_px if pos["direction"] == "LONG" else (entry_px - price) / entry_px
        return max(0.0, entry_usd * (1.0 + ret))

    def _compute_equity(self, strategy: str, prices: dict[str, float]) -> float:
        cash = float(self._portfolio_row(strategy)["cash_usd"])
        pos_val = sum(
            self._position_value(p, prices.get(p["symbol"], float(p["entry_price"])))
            for p in self._open_positions(strategy)
        )
        return cash + pos_val

    def _open_position(self, sig: MajorSignal, prices: dict[str, float]) -> bool:
        s = sig.strategy
        sym = sig.symbol
        now = time.time()
        meta = MAJOR_STRATEGY_META[s]

        # Skip if already open
        existing = self._conn.execute(
            "SELECT id FROM positions WHERE strategy=? AND symbol=?", (s, sym)
        ).fetchone()
        if existing:
            return False

        # Cooldown check
        if self._cooldowns.get((s, sym), 0.0) > now:
            return False

        # Portfolio caps
        positions = self._open_positions(s)
        if len(positions) >= MAX_OPEN_POSITIONS:
            return False

        # Daily loss circuit breaker
        eq = self._compute_equity(s, prices)
        day_start = self._daily_start_eq.get(s, STARTING_BANKROLL)
        if day_start > 0 and (eq - day_start) / day_start <= -DAILY_LOSS_LIMIT_PCT:
            self._log_event(s, sym, "BLOCKED", "Daily loss circuit breaker (-10%) active")
            return False

        cash = float(self._portfolio_row(s)["cash_usd"])
        deployed = sum(float(p["entry_usd"]) for p in positions)
        max_deploy = eq * MAX_EXPOSURE_PCT
        notional = min(eq * MAX_POSITION_PCT, max_deploy - deployed, cash)
        if notional < 2.0:
            return False

        px = prices.get(sym, sig.price)
        if px <= 0:
            return False

        entry_fee = notional * MAKER_LEG_FEE
        extra_taker_fee = notional * (TAKER_LEG_FEE - MAKER_LEG_FEE)
        units = (notional - entry_fee) / px
        stop_px = px * (1.0 - meta.sl_pct) if sig.direction == "LONG" else px * (1.0 + meta.sl_pct)

        self._conn.execute("UPDATE portfolios SET cash_usd=cash_usd-?, taker_fee_delta_usd=taker_fee_delta_usd+? WHERE strategy=?", (notional, extra_taker_fee, s))
        self._conn.execute(
            """
            INSERT INTO positions (strategy, symbol, direction, units, entry_price, entry_usd, entry_fee_usd, stop_price, entry_ts, entry_regime, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (s, sym, sig.direction, units, px, notional, entry_fee, stop_px, now, sig.regime, sig.reason),
        )
        self._log_event(s, sym, f"OPEN_{sig.direction}", f"${notional:.2f} @ ${px:.4f} | SL ${stop_px:.4f} | {sig.reason}")
        return True

    def _close_position(self, pos: sqlite3.Row, exit_px: float, exit_reason: str, regime: str) -> None:
        now = time.time()
        s = str(pos["strategy"])
        sym = str(pos["symbol"])
        direction = str(pos["direction"])
        entry_px = float(pos["entry_price"])
        entry_usd = float(pos["entry_usd"])
        entry_fee = float(pos["entry_fee_usd"])
        entry_ts = float(pos["entry_ts"])

        raw_ret = (exit_px - entry_px) / entry_px if direction == "LONG" else (entry_px - exit_px) / entry_px
        gross_value = max(0.0, entry_usd * (1.0 + raw_ret))
        exit_fee = gross_value * MAKER_LEG_FEE
        extra_taker_fee = gross_value * (TAKER_LEG_FEE - MAKER_LEG_FEE)
        returned_cash = max(0.0, gross_value - exit_fee)
        gross_pnl = gross_value - entry_usd
        total_fee = entry_fee + exit_fee
        net_pnl = returned_cash - entry_usd
        hold_hours = (now - entry_ts) / 3600.0

        self._conn.execute("UPDATE portfolios SET cash_usd=cash_usd+?, taker_fee_delta_usd=taker_fee_delta_usd+? WHERE strategy=?", (returned_cash, extra_taker_fee, s))
        self._conn.execute("DELETE FROM positions WHERE id=?", (pos["id"],))
        self._conn.execute(
            """
            INSERT INTO trades (strategy, symbol, direction, entry_price, exit_price, entry_usd, gross_pnl_usd, fee_usd, net_pnl_usd, ret_pct, entry_ts, exit_ts, hold_hours, exit_reason, regime)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (s, sym, direction, entry_px, exit_px, entry_usd, gross_pnl, total_fee, net_pnl, raw_ret * 100.0, entry_ts, now, hold_hours, exit_reason, regime),
        )
        if exit_reason.startswith("STOP_LOSS"):
            self._cooldowns[(s, sym)] = now + SL_COOLDOWN_SEC
        self._log_event(s, sym, f"CLOSE_{direction}", f"{exit_reason} | {raw_ret*100:+.2f}% | Net ${net_pnl:+.2f}")

    async def run_cycle(self) -> dict[str, Any]:
        async with self._lock:
            now = time.time()
            day_key = time.strftime("%Y-%m-%d", time.gmtime(now))
            try:
                await self.feed.ensure_fresh()
                if hasattr(self.feed, "fetch_live_prices"):
                    prices = await self.feed.fetch_live_prices()
                else:
                    prices = self.feed.latest_prices()
                regime = self.feed.btc_regime

                if day_key != self._daily_key:
                    self._daily_key = day_key
                    for s in self.strategies:
                        self._daily_start_eq[s] = self._compute_equity(s, prices)

                opened = 0
                closed = 0

                # 1. Hard SL / Max-hold checks first
                for s in self.strategies:
                    meta = MAJOR_STRATEGY_META[s]
                    for pos in self._open_positions(s):
                        sym = str(pos["symbol"])
                        px = prices.get(sym, 0.0)
                        if px <= 0:
                            continue
                        hit_sl = (pos["direction"] == "LONG" and px <= float(pos["stop_price"])) or (
                            pos["direction"] == "SHORT" and px >= float(pos["stop_price"])
                        )
                        age_h = (now - float(pos["entry_ts"])) / 3600.0
                        if hit_sl:
                            self._close_position(pos, px, f"STOP_LOSS (-{meta.sl_pct*100:.0f}%)", regime)
                            closed += 1
                        elif age_h >= meta.max_hold_hours:
                            self._close_position(pos, px, f"TIME_STOP ({meta.max_hold_hours:.0f}h)", regime)
                            closed += 1

                # 2. Evaluate completed 4h bars for all MajorArena strategies
                for s in self.strategies:
                    if self.strategy_paused.get(s):
                        continue
                    for sym in self.feed.symbols():
                        bars = self.feed.get_4h(sym)
                        pos = self._conn.execute(
                            "SELECT * FROM positions WHERE strategy=? AND symbol=?", (s, sym)
                        ).fetchone()
                        open_dir = str(pos["direction"]) if pos else None
                        sig = evaluate_major_signals(s, sym, bars, regime, open_direction=open_dir)
                        if not sig:
                            continue
                        if sig.action == "CLOSE" and pos:
                            self._close_position(pos, prices.get(sym, sig.price), sig.reason, regime)
                            closed += 1
                        elif sig.action == "OPEN" and not pos:
                            if self._open_position(sig, prices):
                                opened += 1

                # 3. Record equity history (throttle to every >= 5m or trade event)
                last_eq = self._conn.execute("SELECT MAX(ts) FROM equity_history").fetchone()[0] or 0.0
                if opened or closed or (now - last_eq) >= 300.0:
                    for s in self.strategies:
                        eq = self._compute_equity(s, prices)
                        self._conn.execute(
                            "INSERT INTO equity_history (ts, strategy, equity_usd) VALUES (?, ?, ?)",
                            (now, s, eq),
                        )

                self._conn.commit()
                self.cycle_count += 1
                self.last_cycle_ts = now
                self.last_error = ""
                return {"cycle": self.cycle_count, "regime": regime, "opened": opened, "closed": closed}
            except Exception as exc:
                self.last_error = str(exc)[:200]
                return {"error": self.last_error}

    def reset_arena(self) -> dict[str, Any]:
        now = time.time()
        self._conn.executescript(
            """
            DELETE FROM positions;
            DELETE FROM trades;
            DELETE FROM equity_history;
            DELETE FROM events;
            """
        )
        for s in self.strategies:
            self._conn.execute(
                "UPDATE portfolios SET cash_usd=?, starting_usd=?, taker_fee_delta_usd=0.0, created_ts=? WHERE strategy=?",
                (STARTING_BANKROLL, STARTING_BANKROLL, now, s),
            )
            self._daily_start_eq[s] = STARTING_BANKROLL
        self._cooldowns.clear()
        self._conn.commit()
        return {"status": "reset", "starting_usd": STARTING_BANKROLL}

    def get_snapshot(self) -> dict[str, Any]:
        prices = self.feed.latest_prices()
        portfolios: dict[str, Any] = {}
        open_positions_out: list[dict[str, Any]] = []
        total_eq = 0.0
        total_start = 0.0
        total_fees = 0.0
        all_trades = [dict(r) for r in self._conn.execute("SELECT * FROM trades ORDER BY exit_ts DESC LIMIT 120").fetchall()]

        for s in self.strategies:
            meta = MAJOR_STRATEGY_META[s]
            prow = self._portfolio_row(s)
            cash = float(prow["cash_usd"])
            start = float(prow["starting_usd"])
            taker_delta = float(prow["taker_fee_delta_usd"])
            pos_rows = self._open_positions(s)
            pos_val = 0.0
            for p in pos_rows:
                sym = str(p["symbol"])
                cur_px = prices.get(sym, float(p["entry_price"]))
                val = self._position_value(p, cur_px)
                pos_val += val
                entry_px = float(p["entry_price"])
                raw_ret = (cur_px - entry_px) / entry_px if p["direction"] == "LONG" else (entry_px - cur_px) / entry_px
                open_positions_out.append({
                    "strategy": s,
                    "symbol": sym,
                    "direction": p["direction"],
                    "entry_price": round(entry_px, 6),
                    "current_price": round(cur_px, 6),
                    "entry_usd": round(float(p["entry_usd"]), 2),
                    "stop_price": round(float(p["stop_price"]), 6),
                    "unrealized_pnl_usd": round(val - float(p["entry_usd"]), 2),
                    "unrealized_ret_pct": round(raw_ret * 100.0, 2),
                    "hold_hours": round((time.time() - float(p["entry_ts"])) / 3600.0, 1),
                    "regime": p["entry_regime"],
                    "reason": p["reason"],
                })

            eq = cash + pos_val
            total_eq += eq
            total_start += start
            s_trades = [t for t in all_trades if t["strategy"] == s]
            wins = [t["net_pnl_usd"] for t in s_trades if t["net_pnl_usd"] > 0]
            losses = [abs(t["net_pnl_usd"]) for t in s_trades if t["net_pnl_usd"] <= 0]
            pf = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)
            wr = (len(wins) / len(s_trades) * 100.0) if s_trades else 0.0
            fees_s = sum(t["fee_usd"] for t in s_trades)
            total_fees += fees_s

            # Strategy max DD from equity_history
            eq_rows = self._conn.execute(
                "SELECT equity_usd FROM equity_history WHERE strategy=? ORDER BY ts ASC", (s,)
            ).fetchall()
            peak = start
            max_dd = 0.0
            for er in eq_rows:
                v = float(er["equity_usd"])
                peak = max(peak, v)
                if peak > 0:
                    max_dd = max(max_dd, (peak - v) / peak * 100.0)

            portfolios[s] = {
                "key": s,
                "label": meta.label,
                "direction": meta.direction,
                "timeframe": meta.timeframe,
                "color": meta.color,
                "regime_note": meta.regime_note,
                "description": meta.description,
                "paused": self.strategy_paused.get(s, False),
                "cash_usd": round(cash, 2),
                "equity_usd": round(eq, 2),
                "taker_shadow_equity_usd": round(eq - taker_delta, 2),
                "pnl_usd": round(eq - start, 2),
                "pnl_pct": round((eq - start) / start * 100.0, 2) if start else 0.0,
                "open_count": len(pos_rows),
                "closed_count": len(s_trades),
                "win_rate_pct": round(wr, 1),
                "profit_factor": round(pf, 2),
                "fees_usd": round(fees_s, 3),
                "max_dd_pct": round(max_dd, 2),
                "backtest": {
                    "pf": meta.backtest_pf,
                    "ex2_pf": meta.backtest_ex2_pf,
                    "wr": meta.backtest_wr,
                    "net_usd": meta.backtest_net_usd,
                    "dd_pct": meta.backtest_dd_pct,
                },
            }

        # Equity curve series
        hist_rows = self._conn.execute(
            "SELECT ts, strategy, equity_usd FROM equity_history ORDER BY ts ASC"
        ).fetchall()
        curve_by_ts: dict[int, dict[str, Any]] = {}
        for hr in hist_rows:
            t_bucket = int(float(hr["ts"]))
            curve_by_ts.setdefault(t_bucket, {"ts": t_bucket})[str(hr["strategy"])] = round(float(hr["equity_usd"]), 2)
        equity_curve = [curve_by_ts[k] for k in sorted(curve_by_ts.keys())][-240:]

        # Recent events
        events = [dict(r) for r in self._conn.execute("SELECT ts, strategy, symbol, kind, detail FROM events ORDER BY id DESC LIMIT 40").fetchall()]

        # Goal math ($15-$20/day based on validated 208d backtest portfolio edge)
        bt_net_total = sum(m.backtest_net_usd for m in MAJOR_STRATEGY_META.values())
        bt_pct_per_day = (bt_net_total / (len(MAJOR_STRATEGY_META) * STARTING_BANKROLL)) / 208.3 * 100.0
        cap_for_15 = (15.0 / (bt_pct_per_day / 100.0)) if bt_pct_per_day > 0 else 0.0
        cap_for_20 = (20.0 / (bt_pct_per_day / 100.0)) if bt_pct_per_day > 0 else 0.0
        # 2x perp shadow equity (for validating conservative 2x sizing on low-DD majors)
        for p in portfolios.values():
            pnl_1x = float(p["equity_usd"]) - STARTING_BANKROLL
            p["shadow_2x_equity_usd"] = round(STARTING_BANKROLL + pnl_1x * 2.0, 2)
        total_shadow_2x = round(total_start + (total_eq - total_start) * 2.0, 2)

        return {
            "running": self.running,
            "cycle_count": self.cycle_count,
            "last_cycle_ts": self.last_cycle_ts,
            "last_error": self.last_error,
            "btc_regime": self.feed.btc_regime,
            "btc_price": round(self.feed.btc_price, 2),
            "paxg_price": round(self.feed.paxg_price, 2),
            "feed": self.feed.health,
            "symbols_count": len(self.feed.symbols()),
            "symbols": self.feed.symbols(),
            "combined": {
                "equity_usd": round(total_eq, 2),
                "shadow_2x_equity_usd": total_shadow_2x,
                "starting_usd": round(total_start, 2),
                "pnl_usd": round(total_eq - total_start, 2),
                "pnl_pct": round((total_eq - total_start) / total_start * 100.0, 2) if total_start else 0.0,
                "fees_usd": round(total_fees, 3),
                "bt_pct_per_day": round(bt_pct_per_day, 4),
                "cap_for_15_usd": round(cap_for_15, 0),
                "cap_for_20_usd": round(cap_for_20, 0),
                "cap_for_15_2x_usd": round(cap_for_15 / 2.0, 0),
                "cap_for_20_2x_usd": round(cap_for_20 / 2.0, 0),
            },
            "guardrails": {
                "starting_per_strategy": STARTING_BANKROLL,
                "max_position_pct": MAX_POSITION_PCT * 100,
                "max_exposure_pct": MAX_EXPOSURE_PCT * 100,
                "max_open_positions": MAX_OPEN_POSITIONS,
                "maker_rt_pct": MAKER_LEG_FEE * 200,
                "taker_rt_pct": TAKER_LEG_FEE * 200,
                "daily_loss_limit_pct": DAILY_LOSS_LIMIT_PCT * 100,
                "sl_cooldown_hours": SL_COOLDOWN_SEC / 3600.0,
            },
            "portfolios": portfolios,
            "open_positions": open_positions_out,
            "recent_trades": all_trades[:40],
            "events": events,
            "equity_curve": equity_curve,
        }
