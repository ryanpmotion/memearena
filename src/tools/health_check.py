#!/usr/bin/env python3
"""Automated hourly health, bug & profitability audit for MemeArena.

Stdlib-only so it can run directly with `python3` from cron, launchd, or
Antigravity scheduled automations without activating a virtualenv.

Usage:
    python3 src/tools/health_check.py
    python3 src/tools/health_check.py --url https://memearena-7acn.onrender.com --json
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL = os.getenv("MEMEARENA_URL", "https://memearena-7acn.onrender.com").rstrip("/")
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
HISTORY_PATH = DATA_DIR / "health_history.jsonl"
REPORT_PATH = DATA_DIR / "health_report_latest.md"
LOCAL_WALLETS_PATH = DATA_DIR / "smart_wallets.json"

SEVERITY_ORDER = {"OK": 0, "WARN": 1, "CRITICAL": 2}


def _fetch_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MemeArena-HealthCheck/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_last_history() -> dict[str, Any] | None:
    if not HISTORY_PATH.exists():
        return None
    try:
        lines = [ln.strip() for ln in HISTORY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return None
        return json.loads(lines[-1])
    except Exception:
        return None


def _append_history(entry: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    # Keep history bounded to last 500 checks (~20 days hourly)
    try:
        lines = HISTORY_PATH.read_text(encoding="utf-8").splitlines()
        if len(lines) > 500:
            HISTORY_PATH.write_text("\n".join(lines[-500:]) + "\n", encoding="utf-8")
    except Exception:
        pass


def _load_local_wallets() -> dict[str, dict[str, Any]]:
    if not LOCAL_WALLETS_PATH.exists():
        return {}
    try:
        raw = json.loads(LOCAL_WALLETS_PATH.read_text(encoding="utf-8"))
        return {w["address"]: w for w in (raw.get("wallets") or []) if "address" in w}
    except Exception:
        return {}


def _fmt_ts(ts: float | None) -> str:
    if not ts or ts <= 0:
        return "never"
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _age_str(seconds: float) -> str:
    if seconds < 0:
        return f"{seconds:.0f}s"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def analyze(
    health: dict[str, Any],
    state: dict[str, Any],
    prev: dict[str, Any] | None,
    url: str,
) -> dict[str, Any]:
    now = time.time()
    findings: list[dict[str, str]] = []

    def add(severity: str, category: str, title: str, detail: str, key: str | None = None) -> None:
        item: dict[str, str] = {
            "severity": severity,
            "category": category,
            "title": title,
            "detail": detail,
        }
        if key:
            item["_key"] = key
        findings.append(item)

    engine = state.get("engine") or {}
    feeds = state.get("feeds") or {}
    strategies = state.get("strategies") or {}
    positions = state.get("positions") or []
    trades = state.get("trades") or []
    blocked_events = state.get("blocked_events") or []
    injection_alerts = state.get("injection_alerts") or []
    wallets = state.get("wallets") or []
    wallet_events = state.get("recent_wallet_events") or []

    # 1. Engine & availability checks
    running = bool(engine.get("running", health.get("running", False)))
    kill_switch = bool(engine.get("global_kill_switch", False))
    cycle_count = int(engine.get("cycle_count", health.get("cycle_count", 0)) or 0)
    last_cycle_ts = float(engine.get("last_cycle_ts") or 0.0)
    last_cycle_ms = float(engine.get("last_cycle_duration_ms") or 0.0)
    last_error = str(engine.get("last_error") or "").strip()
    sol_regime = engine.get("sol_regime") or {}

    if not running:
        add("CRITICAL", "engine", "Engine is NOT running", f"running={running} on {url}")
    if kill_switch:
        add("CRITICAL", "engine", "Global kill switch is ACTIVE", "No new trades can execute while kill switch is enabled.")
    if last_error:
        add("WARN", "engine", "Engine reported last_error", last_error)

    if last_cycle_ts > 0:
        stale_sec = now - last_cycle_ts
        if stale_sec > 300:
            add(
                "CRITICAL",
                "engine",
                "Discovery loop stalled",
                f"last_cycle_ts is {_age_str(stale_sec)} old ({_fmt_ts(last_cycle_ts)}). Expected every ~{engine.get('poll_interval_seconds', 35)}s.",
            )
        elif stale_sec > 150:
            add(
                "WARN",
                "engine",
                "Discovery loop delayed",
                f"last_cycle_ts is {_age_str(stale_sec)} old ({_fmt_ts(last_cycle_ts)}).",
            )
    else:
        add("CRITICAL", "engine", "No completed cycle recorded", "last_cycle_ts is missing or 0.")

    if prev is not None:
        prev_cycles = int(prev.get("cycle_count") or 0)
        elapsed_h = max(0.01, (now - float(prev.get("checked_at") or now)) / 3600.0)
        stale_sec = (now - last_cycle_ts) if last_cycle_ts > 0 else 99999.0
        if cycle_count == prev_cycles and elapsed_h >= 0.15:
            add(
                "CRITICAL",
                "engine",
                "Cycle count did not advance since last check",
                f"Stuck at cycle {cycle_count} (previous: {prev_cycles}, {_age_str(now - float(prev.get('checked_at') or now))} ago).",
            )
        elif cycle_count < prev_cycles:
            if stale_sec > 150:
                add(
                    "CRITICAL",
                    "engine",
                    "Cycle count dropped and engine appears stale",
                    f"cycle_count={cycle_count} (previous: {prev_cycles}), last_cycle_ts is {_age_str(stale_sec)} old.",
                )
            else:
                add(
                    "WARN",
                    "engine",
                    "Server restarted/redeployed since last check",
                    f"cycle_count reset {prev_cycles} -> {cycle_count}, but engine is actively running (last cycle {_age_str(stale_sec)} ago).",
                )

    if last_cycle_ms > 15_000:
        add("WARN", "engine", "Slow discovery cycle", f"last_cycle_duration_ms={last_cycle_ms:.0f}ms (>15s).")

    sol_price = float(sol_regime.get("sol_price_usd") or 0.0)
    regime_name = str(sol_regime.get("regime") or "UNKNOWN")
    if sol_price <= 0:
        add("WARN", "regime", "SOL price missing/zero", f"sol_regime={sol_regime}")
    elif regime_name == "RISK_OFF":
        add(
            "WARN",
            "regime",
            "Macro SOL regime is RISK_OFF (new BUYs halted)",
            f"SOL ${sol_price:.2f}, 1h={sol_regime.get('sol_1h_pct')}%, 5m={sol_regime.get('sol_5m_pct')}%.",
        )

    # 2. Feed health checks (rugcheck is on-demand per candidate; Arena v8 uses zero-429 cex_ohlcv_feed)
    if "cex_ohlcv_feed" in feeds:
        expected_ok_feeds = ("dexscreener", "rugcheck", "cex_ohlcv_feed", "hyperliquid_oi_funding", "donch_kc_4h_scan", "rsi_swing_4h_scan", "nfi_bull_1h_scan", "crash_bounce_1h_scan", "scalp_5m_lab_scan", "helius")
        periodic_feeds = {"dexscreener", "donch_kc_4h_scan", "rsi_swing_4h_scan", "nfi_bull_1h_scan", "crash_bounce_1h_scan", "scalp_5m_lab_scan"}
    else:
        expected_ok_feeds = ("dexscreener", "rugcheck", "geckoterminal_1h", "rsi_swing_scan", "bb_reclaim_scan", "pb_reclaim_scan", "helius")
        periodic_feeds = {"dexscreener", "rsi_swing_scan", "bb_reclaim_scan", "pb_reclaim_scan", "helius"}
    for fname in expected_ok_feeds:
        finfo = feeds.get(fname)
        if not finfo:
            add("WARN", "feeds", f"Feed missing: {fname}", "Not present in /api/state feeds payload.")
            continue
        status = str(finfo.get("status") or "unknown")
        err = str(finfo.get("error") or "").strip()
        last_ok = float(finfo.get("last_ok") or 0.0)
        if status not in ("ok", "idle"):
            add("WARN", "feeds", f"Feed degraded: {fname} ({status})", err or "Non-ok feed status.")
        elif err:
            add("WARN", "feeds", f"Feed error: {fname}", err)
        if fname in periodic_feeds and status == "ok" and last_ok > 0 and (now - last_ok) > 600:
            add("WARN", "feeds", f"Feed stale: {fname}", f"last_ok was {_age_str(now - last_ok)} ago.")

    # 3. Strategy activity, starvation & profitability checks
    strat_summary: dict[str, dict[str, Any]] = {}
    blocked_by_strat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for b in blocked_events:
        blocked_by_strat[str(b.get("strategy") or "unknown")].append(b)

    trades_by_strat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in trades:
        trades_by_strat[str(t.get("strategy") or "unknown")].append(t)

    for sname, s in strategies.items():
        eq = float(s.get("equity_usd") or 0.0)
        maker_eq = float(s.get("limit_shadow_equity_usd") or eq)
        fee_saved = float(s.get("limit_fee_saved_usd") or 0.0)
        pnl_pct = float(s.get("total_pnl_pct") or 0.0)
        pnl_usd = float(s.get("total_pnl_usd") or 0.0)
        closed = int(s.get("closed_trades") or 0)
        open_cnt = int(s.get("open_positions_count") or 0)
        blocked_cnt = int(s.get("blocked_count") or 0)
        fees = float(s.get("total_fees_usd") or 0.0)
        wr = float(s.get("win_rate_pct") or 0.0)
        pf = float(s.get("profit_factor") or 0.0)
        exp = float(s.get("expectancy_usd") or 0.0)
        dd = float(s.get("max_drawdown_pct") or 0.0)
        consec_losses = int(s.get("consecutive_losses") or 0)
        paused = bool(s.get("paused", False))

        strat_summary[sname] = {
            "equity_usd": eq,
            "limit_shadow_equity_usd": maker_eq,
            "limit_fee_saved_usd": fee_saved,
            "pnl_pct": pnl_pct,
            "pnl_usd": pnl_usd,
            "closed_trades": closed,
            "open_positions": open_cnt,
            "blocked_count": blocked_cnt,
            "fees_usd": fees,
            "win_rate_pct": wr,
            "profit_factor": pf,
            "expectancy_usd": exp,
            "max_drawdown_pct": dd,
            "paused": paused,
        }

        if paused:
            add("WARN", sname, f"{sname} is PAUSED", "Strategy will not open new positions.")

        if closed >= 5 and maker_eq > 100.0 and eq < 100.0:
            add(
                "WARN",
                sname,
                f"{sname} profitable on Maker ({maker_eq:.2f}) but losing on DEX ({eq:.2f})",
                f"AMM swap fees ate ${fee_saved:.2f} over {closed} trades — execute on CEX/Hyperliquid maker only.",
                key=f"WARN:{sname}:maker_vs_dex_gap",
            )

        # Not moving / not trading detection (4h/1h regime-gated swing strategies intentionally wait in CHOP/BEAR)
        is_1h_swing = sname in ("rsi_swing", "bb_reclaim", "pb_reclaim", "donch_kc_4h", "rsi_swing_4h", "nfi_bull_1h", "crash_bounce_1h", "scalp_5m_lab")
        min_cycles = 400 if sname in ("donch_kc_4h", "rsi_swing_4h", "nfi_bull_1h", "crash_bounce_1h") else (200 if is_1h_swing else 25)
        if closed == 0 and open_cnt == 0 and cycle_count >= min_cycles:
            sev = "WARN" if (blocked_cnt > 0 or regime_name == "RISK_OFF" or is_1h_swing) else "CRITICAL"
            reason_hint = ""
            if is_1h_swing and blocked_cnt <= 5:
                if sname in ("donch_kc_4h", "nfi_bull_1h"):
                    macro_reg = str(engine.get("macro_regime_v8") or "UNKNOWN")
                    reason_hint = f" BULL-only CEX swing strategy waiting for regime/setup (macro_regime_v8={macro_reg})."
                elif sname in ("rsi_swing_4h", "crash_bounce_1h"):
                    reason_hint = " CEX swing strategy waiting for valid extreme setup."
                else:
                    reason_hint = " Very few candidates reached guardrails — check 1h scan filters (LP>=$100k, low-fee DEXes, 1h OHLCV)."
            elif sname == "mean_reversion" and blocked_cnt <= 5:
                reason_hint = " Very few candidates even reached guardrails — check scan filters (1h flush -4.5%..-40%, 5m -0.5%..+30%, B/S>=1.05, LP>=$50k)."
            elif blocked_cnt > 0:
                reason_hint = f" {blocked_cnt} signals blocked by guardrails."
            add(
                sev,
                sname,
                f"{sname} has 0 trades & 0 open positions after {cycle_count} cycles",
                f"Strategy is not trading.{reason_hint}",
                key=f"{sev}:{sname}:zero_trades",
            )

        if prev is not None and not is_1h_swing:
            ps = (prev.get("strategies") or {}).get(sname) or {}
            prev_closed = int(ps.get("closed_trades") or 0)
            prev_open = int(ps.get("open_positions") or 0)
            prev_eq = float(ps.get("equity_usd") or 0.0)
            if closed == prev_closed and open_cnt == 0 and prev_open == 0 and abs(eq - prev_eq) < 1e-6:
                add(
                    "WARN",
                    sname,
                    f"{sname} did not trade or move since last check",
                    f"Equity flat at ${eq:.2f} (closed={closed}, blocked={blocked_cnt}, prev_blocked={ps.get('blocked_count', 0)}).",
                )

        # Blocked reason dominance
        s_blocks = blocked_by_strat.get(sname) or []
        if s_blocks:
            tag_counts: collections.Counter[str] = collections.Counter()
            for b in s_blocks:
                for part in str(b.get("reason") or "").split("|"):
                    tag = part.strip().split(":", 1)[0].strip()
                    if tag:
                        tag_counts[tag] += 1
            top_tags = ", ".join(f"{k}={v}" for k, v in tag_counts.most_common(4))
            if closed == 0 and len(s_blocks) >= 10:
                add(
                    "WARN",
                    sname,
                    f"{sname} heavily blocked ({blocked_cnt} total)",
                    f"Recent block tags: {top_tags}",
                )

        # Profitability & fee-drag checks
        if dd >= 10.0:
            add("CRITICAL", sname, f"{sname} drawdown >= 10%", f"max_drawdown_pct={dd:.2f}%, equity=${eq:.2f}.")
        elif dd >= 6.0:
            add("WARN", sname, f"{sname} elevated drawdown", f"max_drawdown_pct={dd:.2f}%, equity=${eq:.2f}.")

        if consec_losses >= 4:
            add(
                "WARN",
                sname,
                f"{sname} hit {consec_losses} consecutive losses",
                "Cooldown protection may be active.",
                key=f"WARN:{sname}:consec_losses",
            )

        if closed >= 5:
            if exp < 0:
                add(
                    "WARN",
                    sname,
                    f"{sname} negative expectancy (${exp:.3f}/trade)",
                    f"{closed} closed trades, WR={wr:.1f}%, PF={pf:.2f}, PnL={pnl_pct:+.2f}%.",
                    key=f"WARN:{sname}:negative_expectancy",
                )
            if pf > 0 and pf < 1.0:
                add(
                    "WARN",
                    sname,
                    f"{sname} profit factor < 1.0 ({pf:.2f})",
                    f"Gross losses exceed gross wins over {closed} trades.",
                    key=f"WARN:{sname}:pf_below_1",
                )

        # Deep trade-level checks (fees, exit mix, green-turned-red, gap-downs)
        # state["trades"] stores SELL rows with `side=="SELL"` and `reason` (e.g. "STOP_LOSS (-28.3%)"),
        # plus optional `exit_reason`. Ignore open BUY ledger rows.
        s_trades = [
            t
            for t in (trades_by_strat.get(sname) or [])
            if t.get("exit_reason") or str(t.get("side") or "").upper() == "SELL"
        ]
        if s_trades:
            gross_wins = sum(
                float(t.get("realized_pnl_usd") if t.get("realized_pnl_usd") is not None else (t.get("pnl_usd") or 0.0))
                for t in s_trades
                if float(t.get("realized_pnl_usd") if t.get("realized_pnl_usd") is not None else (t.get("pnl_usd") or 0.0)) > 0
            )
            if gross_wins > 0 and (fees / gross_wins) > 0.25:
                add(
                    "WARN",
                    sname,
                    f"{sname} high fee drag ({fees / gross_wins * 100:.0f}% of gross wins)",
                    f"total_fees=${fees:.2f} vs gross_wins=${gross_wins:.2f}. Pass bar is <25%.",
                    key=f"WARN:{sname}:high_fee_drag",
                )
            elif gross_wins == 0 and fees > 0.50:
                add(
                    "WARN",
                    sname,
                    f"{sname} fees piling up with $0 gross wins",
                    f"total_fees=${fees:.2f} across {len(s_trades)} trades.",
                )

            def _exit_tag(t: dict[str, Any]) -> str:
                raw = str(t.get("exit_reason") or t.get("reason") or "UNKNOWN")
                return raw.split("(", 1)[0].strip() or "UNKNOWN"

            exit_counts = collections.Counter(_exit_tag(t) for t in s_trades)
            winning_exit_tags = (
                "PARTIAL_TP1",
                "TAKE_PROFIT",
                "TRAILING_STOP",
                "SCALP_TP",
                "RSI_4H_EXIT",
                "CRASH_BOUNCE_EXIT",
                "NFI_EXIT",
                "NFI_TRAIL",
                "CHANDELIER_TRAIL",
                "DONCH_EXIT",
            )
            if len(s_trades) >= 6:
                for bad_exit in ("STALL_EXIT", "SMART_WALLET_EXIT"):
                    if exit_counts[bad_exit] / len(s_trades) >= 0.70:
                        add(
                            "WARN",
                            sname,
                            f"{sname} exit skew: {exit_counts[bad_exit]}/{len(s_trades)} {bad_exit}",
                            f"Exit breakdown: {dict(exit_counts)}",
                        )
                if sum(exit_counts[tag] for tag in winning_exit_tags) == 0:
                    add(
                        "WARN",
                        sname,
                        f"{sname} zero winning-target exits (TP1/TP2/Trail)",
                        f"Exit breakdown: {dict(exit_counts)}",
                    )

            for t in s_trades:
                ep = float(t.get("entry_price") or 0.0)
                xp = float(t.get("exit_price") or 0.0)
                raw_pnl = t.get("realized_pnl_usd") if t.get("realized_pnl_usd") is not None else t.get("pnl_usd")
                pnl = float(raw_pnl or 0.0)
                raw_reason = str(t.get("exit_reason") or t.get("reason") or "")
                pnl_p = t.get("pnl_pct")
                if pnl_p is None:
                    m_pct = re.search(r"([+-]?\d+(?:\.\d+)?)%", raw_reason)
                    pnl_p = float(m_pct.group(1)) if m_pct else 0.0
                else:
                    pnl_p = float(pnl_p)
                if ep > 0 and xp > ep and pnl < 0:
                    add(
                        "WARN",
                        sname,
                        f"Green price move turned negative by fees ({t.get('symbol', '?')})",
                        f"Price {(xp/ep - 1)*100:+.1f}% but net PnL ${pnl:+.2f} ({raw_reason}).",
                    )
                trade_ts = float(t.get("timestamp") or 0.0)
                is_stale_trade = trade_ts > 0.0 and (now - trade_ts) > 21600.0
                if (not is_stale_trade) and (pnl_p <= -30.0 or ("STOP_LOSS" in raw_reason and pnl_p <= -26.0)):
                    add(
                        "WARN",
                        sname,
                        f"Stop-loss gap-down ({t.get('symbol', '?')})",
                        f"Exited at {pnl_p:.1f}% ({raw_reason}), worse than -22% SL.",
                    )

    # 4. Cross-strategy overlap
    if len(strategies) >= 2 and trades:
        mints_by_strat = {
            s: {str(t.get("mint") or "") for t in ts if t.get("mint")}
            for s, ts in trades_by_strat.items()
        }
        names = list(mints_by_strat.keys())
        if len(names) >= 2:
            overlap = mints_by_strat[names[0]] & mints_by_strat[names[1]]
            union = mints_by_strat[names[0]] | mints_by_strat[names[1]]
            if union and len(overlap) / len(union) >= 0.5:
                add(
                    "WARN",
                    "portfolio",
                    "High cross-strategy token correlation",
                    f"{len(overlap)}/{len(union)} traded mints shared between {names[0]} and {names[1]}.",
                )

    # 5. Smart-wallet & arb-bot checks
    local_wallets = _load_local_wallets()
    for w in wallets:
        addr = str(w.get("address") or "")
        lw = local_wallets.get(addr)
        if lw and lw.get("label") != w.get("label"):
            add(
                "WARN",
                "wallets",
                "Local/live smart_wallets.json drift",
                f"{addr[:8]}... local label='{lw.get('label')}' vs live label='{w.get('label')}'. Commit & push data/smart_wallets.json.",
            )

    by_wallet_mint: dict[tuple[str, str], list[tuple[str, float]]] = collections.defaultdict(list)
    latest_by_wallet: dict[str, float] = {}
    for ev in wallet_events:
        lbl = str(ev.get("label") or ev.get("wallet") or "unknown")
        mint = str(ev.get("mint") or "")
        side = str(ev.get("side") or "").upper()
        ts = float(ev.get("timestamp") or 0.0)
        if ts > latest_by_wallet.get(lbl, 0.0):
            latest_by_wallet[lbl] = ts
        if mint and side in ("BUY", "SELL") and ts > 0:
            by_wallet_mint[(lbl, mint)].append((side, ts))

    flips_by_wallet: dict[str, list[str]] = collections.defaultdict(list)
    for (lbl, mint), evs in by_wallet_mint.items():
        buys = [t for s, t in evs if s == "BUY"]
        sells = [t for s, t in evs if s == "SELL"]
        for bt in buys:
            for st in sells:
                if abs(st - bt) <= 600:
                    flips_by_wallet[lbl].append(f"{mint[:8]}... within {abs(st - bt):.0f}s")
                    break
            if flips_by_wallet[lbl] and flips_by_wallet[lbl][-1].startswith(f"{mint[:8]}..."):
                break

    # Only WARN on repeated flip-bot behavior (>=2 flips); single isolated rebalance is noisy
    for lbl, wallet_flips in flips_by_wallet.items():
        if len(wallet_flips) >= 2:
            add(
                "WARN",
                "wallets",
                f"Repeated arb/flip-bot activity in tracked wallet: {lbl}",
                f"{len(wallet_flips)} quick flips: " + ", ".join(wallet_flips[:3]),
            )

    for w in wallets:
        if not w.get("enabled", True):
            continue
        lbl = str(w.get("label") or w.get("address", "")[:8])
        last_ev = latest_by_wallet.get(lbl, 0.0)
        if last_ev == 0.0:
            add("WARN", "wallets", f"Tracked wallet has 0 recent events: {lbl}", str(w.get("address") or ""))
        elif (now - last_ev) > 86_400:
            add(
                "WARN",
                "wallets",
                f"Tracked wallet dormant: {lbl}",
                f"Latest event was {_age_str(now - last_ev)} ago ({_fmt_ts(last_ev)}).",
            )

    # 6. Injection alerts
    if injection_alerts:
        add(
            "WARN",
            "security",
            f"{len(injection_alerts)} prompt-injection alert(s) logged",
            f"Latest: {injection_alerts[0].get('symbol', '?')} flags={injection_alerts[0].get('flags')}",
        )

    # Tag findings as NEW vs persistent compared to the previous check (for alert deduplication)
    prev_keys = set(prev.get("finding_keys") or []) if prev is not None else set()
    finding_keys: list[str] = []
    new_finding_count = 0
    for f in findings:
        key = f.pop("_key", None) or f"{f['severity']}:{f['category']}:{f['title']}"
        finding_keys.append(key)
        is_new = key not in prev_keys
        f["is_new"] = is_new
        if is_new:
            new_finding_count += 1

    # Overall status
    max_sev = max((SEVERITY_ORDER[f["severity"]] for f in findings), default=0)
    overall = {0: "OK", 1: "WARN", 2: "CRITICAL"}[max_sev]

    return {
        "checked_at": now,
        "checked_at_utc": _fmt_ts(now),
        "url": url,
        "overall": overall,
        "cycle_count": cycle_count,
        "last_cycle_ts": last_cycle_ts,
        "last_cycle_duration_ms": last_cycle_ms,
        "sol_regime": sol_regime,
        "macro_regime_v8": str(engine.get("macro_regime_v8") or "UNKNOWN"),
        "open_positions_total": len(positions),
        "closed_trades_total": len(trades),
        "strategies": strat_summary,
        "findings": findings,
        "finding_keys": finding_keys,
        "new_finding_count": new_finding_count,
    }


def analyze_major(
    major_state: dict[str, Any] | None,
    prev_major: dict[str, Any] | None = None,
    now: float | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """Audit isolated MajorArena (/api/major/state) without affecting MemeArena checks."""
    if not major_state:
        return None, []
    ts_now = now if now is not None else time.time()
    findings: list[dict[str, str]] = []

    def add(severity: str, title: str, detail: str) -> None:
        findings.append({"severity": severity, "category": "major", "title": title, "detail": detail})

    cycles = int(major_state.get("cycle_count") or 0)
    last_ts = float(major_state.get("last_cycle_ts") or 0.0)
    running = bool(major_state.get("running", True))
    last_err = str(major_state.get("last_error") or "")
    feed = major_state.get("feed") or {}
    portfolios = major_state.get("portfolios") or {}
    combined = major_state.get("combined") or {}

    if not running:
        add("WARN", "MajorArena engine paused", "running=false on /api/major/state.")
    if last_err:
        add("WARN", "MajorArena engine error", last_err[:160])
    if cycles > 0 and last_ts > 0 and (ts_now - last_ts) > 1200.0:
        add("CRITICAL", "MajorArena cycle stalled", f"Last poll was {_age_str(ts_now - last_ts)} ago.")
    if prev_major and cycles > 0 and int(prev_major.get("cycle_count") or 0) == cycles and (ts_now - last_ts) > 900.0:
        add("WARN", "MajorArena cycle count unchanged", f"Stuck at cycle {cycles}.")
    if feed.get("status") == "degraded":
        add("WARN", "MajorArena Binance Vision feed degraded", str(feed.get("error") or "status=degraded"))
    if int(feed.get("items") or 0) == 0 and cycles > 0:
        add("WARN", "MajorArena feed returned 0 coins", "Check Binance Vision connectivity.")

    for sname, p in portfolios.items():
        dd = float(p.get("max_dd_pct") or 0.0)
        if dd >= 12.0:
            add("WARN", f"MajorArena drawdown elevated: {sname}", f"Max DD {dd:.1f}% (>=12%).")

    summary = {
        "cycle_count": cycles,
        "last_cycle_ts": last_ts,
        "btc_regime": major_state.get("btc_regime", "UNKNOWN"),
        "btc_price": float(major_state.get("btc_price") or 0.0),
        "paxg_price": float(major_state.get("paxg_price") or 0.0),
        "feed_status": feed.get("status", "idle"),
        "feed_items": int(feed.get("items") or 0),
        "combined_equity_usd": float(combined.get("equity_usd") or 0.0),
        "combined_pnl_pct": float(combined.get("pnl_pct") or 0.0),
        "shadow_2x_equity_usd": float(combined.get("shadow_2x_equity_usd") or combined.get("equity_usd") or 0.0),
        "open_count": sum(int(p.get("open_count") or 0) for p in portfolios.values()),
        "closed_count": sum(int(p.get("closed_count") or 0) for p in portfolios.values()),
        "portfolios": {
            k: {
                "equity_usd": float(v.get("equity_usd") or 0.0),
                "pnl_pct": float(v.get("pnl_pct") or 0.0),
                "open_count": int(v.get("open_count") or 0),
                "closed_count": int(v.get("closed_count") or 0),
                "direction": str(v.get("direction") or ""),
            }
            for k, v in portfolios.items()
        },
    }
    return summary, findings


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# MemeArena Hourly Check — **{report['overall']}**",
        f"- **Checked:** {report['checked_at_utc']}",
        f"- **Target:** {report['url']}",
        f"- **Cycle:** `{report['cycle_count']}` (last duration `{report.get('last_cycle_duration_ms', 0):.0f}ms`)",
        f"- **SOL Regime:** `{report['sol_regime'].get('regime', 'UNKNOWN')}` "
        f"(${report['sol_regime'].get('sol_price_usd', 0):.2f}, "
        f"1h `{report['sol_regime'].get('sol_1h_pct', 0)}%`, "
        f"5m `{report['sol_regime'].get('sol_5m_pct', 0)}%`) | "
        f"**Macro v8:** `{report.get('macro_regime_v8', 'UNKNOWN')}`",
        "",
        "## Strategies",
        "| Strategy | Equity | Maker Eq | PnL | Open | Closed | Blocked | Fees | WR | PF | Expectancy | Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in report["strategies"].items():
        maker_eq = float(s.get("limit_shadow_equity_usd") or s["equity_usd"])
        lines.append(
            f"| `{name}` | ${s['equity_usd']:.2f} | ${maker_eq:.2f} | {s['pnl_pct']:+.2f}% | "
            f"{s['open_positions']} | {s['closed_trades']} | {s['blocked_count']} | "
            f"${s['fees_usd']:.2f} | {s['win_rate_pct']:.1f}% | {s['profit_factor']:.2f} | "
            f"${s['expectancy_usd']:+.3f} | {s['max_drawdown_pct']:.2f}% |"
        )
    major = report.get("major")
    if major:
        lines.append("")
        lines.append(
            f"## MajorArena (`/major`) — `{major['btc_regime']}` "
            f"(BTC `${major['btc_price']:,.0f}` | PAXG `${major['paxg_price']:,.0f}` | "
            f"Cycle `{major['cycle_count']}` | Feed `{major['feed_status']}/{major['feed_items']}`)"
        )
        lines.append(
            f"- Combined: **${major['combined_equity_usd']:.2f}** (`{major['combined_pnl_pct']:+.2f}%`) | "
            f"2x Shadow: **${major['shadow_2x_equity_usd']:.2f}** | "
            f"Open/Closed: `{major['open_count']}/{major['closed_count']}`"
        )
        for k, v in (major.get("portfolios") or {}).items():
            lines.append(
                f"  - `{k}` ({v['direction']}): `${v['equity_usd']:.2f}` (`{v['pnl_pct']:+.2f}%`, {v['open_count']}o/{v['closed_count']}c)"
            )
    lines.append("")
    findings = report["findings"]
    if not findings:
        lines.append("## Findings\n- ✅ No bugs, stalls, or irregularities detected.")
    else:
        new_cnt = report.get("new_finding_count", len(findings))
        lines.append(f"## Findings ({len(findings)}, {new_cnt} new)")
        for f in findings:
            icon = "🔴" if f["severity"] == "CRITICAL" else "🟡"
            badge = " `[NEW]`" if f.get("is_new") else ""
            lines.append(f"- {icon} **[{f['severity']}] ({f['category']}) {f['title']}**{badge} — {f['detail']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check MemeArena live health, stalls, bugs, and profitability.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Base URL of MemeArena server")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    parser.add_argument("--no-save", action="store_true", help="Do not update data/health_history.jsonl or report file")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    prev = _load_last_history()

    try:
        health = _fetch_json(f"{url}/health", timeout=20)
        state = _fetch_json(f"{url}/api/state", timeout=25)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        now = time.time()
        report = {
            "checked_at": now,
            "checked_at_utc": _fmt_ts(now),
            "url": url,
            "overall": "CRITICAL",
            "cycle_count": 0,
            "last_cycle_ts": 0.0,
            "last_cycle_duration_ms": 0.0,
            "sol_regime": {},
            "open_positions_total": 0,
            "closed_trades_total": 0,
            "strategies": {},
            "findings": [
                {
                    "severity": "CRITICAL",
                    "category": "availability",
                    "title": "MemeArena unreachable or returned invalid JSON",
                    "detail": str(exc),
                }
            ],
        }
    else:
        report = analyze(health, state, prev, url)
        # Also audit isolated MajorArena (/api/major/state) without breaking MemeArena on older deploys
        major_state: dict[str, Any] | None = None
        try:
            major_state = _fetch_json(f"{url}/api/major/state", timeout=15)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                major_state = None
            else:
                major_state = {"running": False, "last_error": f"HTTP {exc.code}", "feed": {"status": "degraded"}}
        except Exception as exc:
            major_state = {"running": False, "last_error": str(exc)[:120], "feed": {"status": "degraded"}}

        prev_major = prev.get("major") if prev else None
        major_summary, major_findings = analyze_major(major_state, prev_major=prev_major, now=report["checked_at"])
        if major_summary is not None:
            report["major"] = major_summary
        if major_findings:
            prev_keys = set(prev.get("finding_keys") or []) if prev is not None else set()
            for f in major_findings:
                key = f"{f['severity']}:{f['category']}:{f['title']}"
                report.setdefault("finding_keys", []).append(key)
                is_new = key not in prev_keys
                f["is_new"] = is_new
                if is_new:
                    report["new_finding_count"] = int(report.get("new_finding_count", 0)) + 1
                report["findings"].append(f)
            max_sev = max((SEVERITY_ORDER[f["severity"]] for f in report["findings"]), default=0)
            report["overall"] = {0: "OK", 1: "WARN", 2: "CRITICAL"}[max_sev]

    if not args.no_save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        history_entry = {
            "checked_at": report["checked_at"],
            "overall": report["overall"],
            "cycle_count": report["cycle_count"],
            "strategies": report["strategies"],
            "major": report.get("major"),
            "finding_count": len(report["findings"]),
            "finding_keys": report.get("finding_keys", []),
            "new_finding_count": report.get("new_finding_count", len(report["findings"])),
        }
        _append_history(history_entry)
        REPORT_PATH.write_text(render_markdown(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report))

    return SEVERITY_ORDER[report["overall"]]


if __name__ == "__main__":
    raise SystemExit(main())
