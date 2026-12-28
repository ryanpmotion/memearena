from __future__ import annotations

import time
from typing import Any

from src.config import RiskConfig
from src.models import (
    GuardrailDecision,
    RugCheckReport,
    StrategySignal,
)
from src.security.sanitizer import sanitize_many


LOW_FEE_DEXES = ("raydium", "orca", "meteora", "jupiter", "lifinity", "phoenix")


def dex_swap_fee_bps(dex_id: str, cfg: RiskConfig) -> int:
    """Return realistic per-leg swap fee in basis points based on actual Solana DEX."""
    d = (dex_id or "").lower()
    if any(name in d for name in LOW_FEE_DEXES):
        return cfg.swap_fee_bps  # 0.25% (Raydium/Orca/Meteora)
    if any(name in d for name in ("pump", "moonshot", "bonk")):
        return cfg.high_fee_dex_bps  # 1.00% (Pump.fun/PumpSwap/Moonshot)
    return max(cfg.swap_fee_bps, 40)  # conservative middle fallback (0.40%)


class RiskGuardrails:
    """Immutable, deterministic guardrail gate shared by both trading strategies.

    Nothing in an external token description, social post, or signal payload
    can relax or bypass these checks.
    """

    def __init__(self, risk_config: RiskConfig) -> None:
        self.cfg = risk_config

    def evaluate_buy(
        self,
        signal: StrategySignal,
        equity_usd: float,
        cash_usd: float,
        open_positions: list[dict[str, Any]],
        daily_pnl_usd: float,
        day_start_equity_usd: float,
        consecutive_losses: int,
        last_loss_ts: float,
        last_token_trade_ts: float | None,
        rug_report: RugCheckReport | None,
        kill_switch_active: bool,
        token_cooldown_override_seconds: int | None = None,
        regime_size_mult: float = 1.0,
    ) -> GuardrailDecision:
        checks: dict[str, bool] = {}
        reasons: list[str] = []
        now = time.time()

        # 1. Kill switch & macro SOL regime gate
        checks["kill_switch_clear"] = not kill_switch_active
        if kill_switch_active:
            reasons.append("BLOCKED_KILL_SWITCH: Strategy or global kill switch is active")

        regime_ok = regime_size_mult > 0.0
        checks["macro_regime_ok"] = regime_ok
        if not regime_ok:
            reasons.append("BLOCKED_RISK_OFF_REGIME: SOL 1h dump < -5%; pausing new entries")

        # 2. Adversarial description / prompt-injection shield
        untrusted = [
            signal.name,
            signal.symbol,
            signal.market.name,
            signal.market.symbol,
            signal.market.description,
            *signal.untrusted_texts,
        ]
        sanitized = sanitize_many(untrusted)
        checks["injection_shield_pass"] = not sanitized.is_blocked
        if sanitized.is_blocked:
            reasons.append(
                f"BLOCKED_INJECTION_ATTEMPT (score={sanitized.injection_score}): "
                + ", ".join(sanitized.threat_flags)
            )

        # 3. Duplicate position check
        already_open = any(p["mint"] == signal.mint for p in open_positions)
        checks["not_already_holding"] = not already_open
        if already_open:
            reasons.append("BLOCKED_ALREADY_OPEN: Already holding this token")

        # 4. Token re-entry cooldown (supports asymmetric SL 3h / rug 24h lockouts)
        required_cooldown = (
            token_cooldown_override_seconds
            if token_cooldown_override_seconds is not None
            else self.cfg.token_cooldown_seconds
        )
        cooldown_ok = (
            last_token_trade_ts is None
            or (now - last_token_trade_ts) >= required_cooldown
        )
        checks["token_cooldown_ok"] = cooldown_ok
        if not cooldown_ok:
            remaining = int(required_cooldown - (now - (last_token_trade_ts or 0)))
            reasons.append(f"BLOCKED_COOLDOWN: Wait {remaining}s before re-entering")

        # 5. Daily loss circuit breaker
        base_equity = max(day_start_equity_usd, 1.0)
        daily_loss_pct = (-daily_pnl_usd / base_equity) if daily_pnl_usd < 0 else 0.0
        daily_ok = daily_loss_pct < self.cfg.daily_loss_limit_pct
        checks["daily_loss_limit_ok"] = daily_ok
        if not daily_ok:
            reasons.append(
                f"BLOCKED_DAILY_LOSS_LIMIT: Down {daily_loss_pct*100:.1f}% today "
                f"(limit {self.cfg.daily_loss_limit_pct*100:.1f}%)"
            )

        # 6. Consecutive loss pause
        consec_ok = (
            consecutive_losses < self.cfg.max_consecutive_losses
            or (now - last_loss_ts) >= self.cfg.loss_cooldown_seconds
        )
        checks["consecutive_loss_ok"] = consec_ok
        if not consec_ok:
            rem = int(self.cfg.loss_cooldown_seconds - (now - last_loss_ts))
            reasons.append(
                f"BLOCKED_LOSS_STREAK: {consecutive_losses} straight losses; cooldown {rem}s"
            )

        # 7. Max concurrent positions
        slots_ok = len(open_positions) < self.cfg.max_open_positions
        checks["max_positions_ok"] = slots_ok
        if not slots_ok:
            reasons.append(
                f"BLOCKED_MAX_POSITIONS: {len(open_positions)}/{self.cfg.max_open_positions} slots full"
            )

        # 8. Market data validity & quality checks
        m = signal.market
        price_ok = m.price_usd > 0
        checks["valid_price"] = price_ok
        if not price_ok:
            reasons.append("BLOCKED_NO_PRICE: Token price is zero or missing")

        liq_ok = m.liquidity_usd >= self.cfg.min_liquidity_usd
        checks["min_liquidity_ok"] = liq_ok
        if not liq_ok:
            reasons.append(
                f"BLOCKED_LOW_LIQUIDITY: ${m.liquidity_usd:,.0f} < ${self.cfg.min_liquidity_usd:,.0f}"
            )

        is_1h_swing = signal.strategy in ("rsi_swing", "bb_reclaim", "pb_reclaim")
        min_vol5 = 500.0 if is_1h_swing else self.cfg.min_volume_5m_usd
        vol5_ok = m.volume_5m_usd >= min_vol5
        checks["min_volume_5m_ok"] = vol5_ok
        if not vol5_ok:
            reasons.append(
                f"BLOCKED_LOW_VOLUME_5M: ${m.volume_5m_usd:,.0f} < ${min_vol5:,.0f}"
            )

        vol1h_ok = m.volume_1h_usd >= self.cfg.min_volume_1h_usd
        checks["min_volume_1h_ok"] = vol1h_ok
        if not vol1h_ok:
            reasons.append(
                f"BLOCKED_LOW_VOLUME_1H: ${m.volume_1h_usd:,.0f} < ${self.cfg.min_volume_1h_usd:,.0f}"
            )

        age_ok = m.pair_age_minutes >= self.cfg.min_pair_age_minutes
        checks["min_pair_age_ok"] = age_ok
        if not age_ok:
            reasons.append(
                f"BLOCKED_TOO_NEW: Pair age {m.pair_age_minutes:.1f}m < {self.cfg.min_pair_age_minutes:.1f}m"
            )

        pump_ok = m.price_change_5m_pct <= self.cfg.max_price_change_5m_pct
        checks["anti_fomo_ok"] = pump_ok
        if not pump_ok:
            reasons.append(
                f"BLOCKED_CHASING_PUMP: +{m.price_change_5m_pct:.1f}% in 5m > +{self.cfg.max_price_change_5m_pct:.1f}%"
            )

        buy_sell_ratio = m.buys_5m / max(m.sells_5m, 1)
        bs_ok = True if is_1h_swing else ((m.buys_5m >= 5) and (buy_sell_ratio >= self.cfg.min_buy_sell_ratio_5m))
        checks["buy_pressure_ok"] = bs_ok
        if not bs_ok:
            reasons.append(
                f"BLOCKED_WEAK_BUY_FLOW: {m.buys_5m}B/{m.sells_5m}S (ratio {buy_sell_ratio:.2f})"
            )

        # 9. On-chain RugCheck safety verification (fail-closed)
        if rug_report is None or not rug_report.available:
            rug_ok = not self.cfg.fail_closed_on_rugcheck_error
            checks["rugcheck_available"] = False
            if not rug_ok:
                err_detail = rug_report.error if rug_report else "missing report"
                reasons.append(f"BLOCKED_RUGCHECK_UNAVAILABLE: fail-closed ({err_detail})")
        else:
            checks["rugcheck_available"] = True
            score_ok = rug_report.score <= self.cfg.max_rugcheck_score
            checks["rugcheck_score_ok"] = score_ok
            if not score_ok:
                reasons.append(
                    f"BLOCKED_RUG_SCORE: {rug_report.score} > {self.cfg.max_rugcheck_score} ({rug_report.risk_level})"
                )

            if self.cfg.reject_mint_authority:
                mint_ok = not rug_report.mint_authority_active
                checks["mint_authority_revoked"] = mint_ok
                if not mint_ok:
                    reasons.append("BLOCKED_MINT_AUTHORITY: Dev can still mint more tokens")

            if self.cfg.reject_freeze_authority:
                freeze_ok = not rug_report.freeze_authority_active
                checks["freeze_authority_revoked"] = freeze_ok
                if not freeze_ok:
                    reasons.append("BLOCKED_FREEZE_AUTHORITY: Dev can freeze your wallet")

            top10_ok = rug_report.top10_holders_pct <= self.cfg.max_top10_holders_pct
            checks["top10_holders_ok"] = top10_ok
            if not top10_ok:
                reasons.append(
                    f"BLOCKED_TOP10_CONCENTRATION: {rug_report.top10_holders_pct:.1f}% > {self.cfg.max_top10_holders_pct:.1f}%"
                )

            single_ok = rug_report.single_holder_pct <= self.cfg.max_single_holder_pct
            checks["single_holder_ok"] = single_ok
            if not single_ok:
                reasons.append(
                    f"BLOCKED_SINGLE_WHALE: {rug_report.single_holder_pct:.1f}% > {self.cfg.max_single_holder_pct:.1f}%"
                )

            # Inspect RugCheck risk labels for bundle / insider / honeypot / Token-2022 traps
            bad_keywords = ("bundle", "insider", "honeypot", "transfer fee", "permanent delegate")
            flagged_risks = [
                rk for rk in (rug_report.risks or []) if any(kw in rk.lower() for kw in bad_keywords)
            ]
            bundle_ok = len(flagged_risks) == 0
            checks["no_bundle_or_insider_risk"] = bundle_ok
            if not bundle_ok:
                reasons.append("BLOCKED_RUGCHECK_RISK_LABEL: " + ", ".join(flagged_risks[:2]))

        # 10. Deterministic position sizing (clamped hard by equity & exposure caps)
        current_exposure_usd = sum(float(p.get("current_value_usd", p.get("size_usd", 0.0))) for p in open_positions)
        max_exposure_usd = equity_usd * self.cfg.max_portfolio_exposure_pct
        remaining_exposure_usd = max(0.0, max_exposure_usd - current_exposure_usd)

        # 10. Deterministic volatility- & regime-scaled sizing (hard-capped by max_position_pct)
        clamped_conf = max(0.0, min(1.0, float(signal.confidence)))
        target_pct = self.cfg.max_position_pct * (0.60 + 0.40 * clamped_conf)

        # Volatility scaling: shrink size on wild vertical 5m moves (fractional risk control)
        vol_5m_abs = abs(m.price_change_5m_pct)
        if vol_5m_abs >= 60.0:
            vol_mult = 0.55
        elif vol_5m_abs >= 30.0:
            vol_mult = 0.75
        else:
            vol_mult = 1.0

        regime_mult = max(0.0, min(1.0, float(regime_size_mult)))
        target_size_usd = equity_usd * target_pct * vol_mult * regime_mult

        # Leave cash buffer for fees
        usable_cash = max(0.0, cash_usd - self.cfg.solana_network_fee_usd - 0.50)
        adjusted_size = min(
            target_size_usd,
            equity_usd * self.cfg.max_position_pct,
            remaining_exposure_usd,
            usable_cash,
        )

        # Also cap trade size to 0.5% of pool liquidity so we don't simulate fantasy fills
        if m.liquidity_usd > 0:
            adjusted_size = min(adjusted_size, m.liquidity_usd * 0.005)

        adjusted_size = round(adjusted_size, 2)
        size_ok = adjusted_size >= self.cfg.min_position_usd
        checks["exposure_and_size_ok"] = size_ok
        if not size_ok:
            reasons.append(
                f"BLOCKED_EXPOSURE_OR_CASH_CAP: allowed=${adjusted_size:.2f} "
                f"(deployed=${current_exposure_usd:.2f}/${max_exposure_usd:.2f}, cash=${cash_usd:.2f})"
            )

        # 11. Round-trip fee + slippage hurdle (blocks high-fee Pump.fun churn on thin pools)
        if adjusted_size > 0:
            fee_bps_leg = dex_swap_fee_bps(m.dex_id, self.cfg)
            base_slip = 15 if m.liquidity_usd >= 150_000 else (25 if m.liquidity_usd >= 50_000 else 45)
            impact_bps = int((adjusted_size / max(m.liquidity_usd, 1.0)) * 5_000)
            slip_bps_leg = min(self.cfg.max_slippage_bps, base_slip + impact_bps)
            fixed_gas_pct = (self.cfg.solana_network_fee_usd * 2.0 / adjusted_size) * 100.0
            est_rt_cost_pct = ((fee_bps_leg + slip_bps_leg) * 2.0 / 100.0) + fixed_gas_pct
            fee_ok = est_rt_cost_pct <= self.cfg.max_roundtrip_cost_pct
            checks["fee_hurdle_ok"] = fee_ok
            if not fee_ok:
                reasons.append(
                    f"BLOCKED_EXCESSIVE_FEE_DRAG: est round-trip {est_rt_cost_pct:.2f}% > "
                    f"{self.cfg.max_roundtrip_cost_pct:.2f}% (dex={m.dex_id or 'unknown'})"
                )

        approved = all(checks.values()) and len(reasons) == 0
        return GuardrailDecision(
            approved=approved,
            adjusted_size_usd=adjusted_size if approved else 0.0,
            reasons=reasons,
            checks=checks,
            sanitized=sanitized,
            rug_report=rug_report,
        )
