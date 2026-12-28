from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class RiskConfig:
    """Hard deterministic risk guardrails.

    These values are frozen and can NEVER be overridden by token descriptions,
    social media text, external metadata, or signal confidence scores.
    """

    # Capital protection (tuned for $100 bankroll per strategy)
    max_position_pct: float = 0.08          # Max 8% of equity ($8 on $100) per trade
    min_position_usd: float = 2.00          # Skip dust trades under $2
    max_portfolio_exposure_pct: float = 0.40  # Max 40% deployed ($40), >=60% cash reserve
    max_open_positions: int = 5             # Max concurrent positions per strategy
    max_strategies_per_mint: int = 1        # Portfolio-level duplicate-mint cap across strategies
    daily_loss_limit_pct: float = 0.12      # -12% daily equity drop triggers circuit breaker
    max_consecutive_losses: int = 4         # Pause new entries after 4 straight losing exits
    loss_cooldown_seconds: int = 1800       # 30m pause after hitting consecutive loss limit
    token_cooldown_seconds: int = 3600      # 60m cooldown before re-buying same token
    stop_loss_cooldown_seconds: int = 10800 # 3h lockout after a stop-loss exit (Freqtrade style)
    rug_blacklist_seconds: int = 86400      # 24h blacklist after liquidity-drop / rug exit

    # Market quality filters (v4: steer into thicker, low-slippage pools)
    min_liquidity_usd: float = 50_000.0     # Raised $30k -> $50k to cut slippage & thin-pool rugs
    min_volume_5m_usd: float = 2_500.0
    min_volume_1h_usd: float = 12_000.0
    min_pair_age_minutes: float = 5.0
    max_price_change_5m_pct: float = 150.0  # Don't chase vertical blow-off candles
    min_buy_sell_ratio_5m: float = 0.90     # Require reasonable real buying participation

    # RugCheck / on-chain safety filters
    fail_closed_on_rugcheck_error: bool = True
    max_rugcheck_score: int = 2500          # Tightened from 3500 -> 2500
    reject_mint_authority: bool = True
    reject_freeze_authority: bool = True
    max_top10_holders_pct: float = 65.0
    max_single_holder_pct: float = 18.0

    # Execution realism (v4: DEX-aware routing, AMM impact math, fee-hurdle guard)
    max_slippage_bps: int = 200             # Tighter 2.0% cap (blocks sandwich-prone fills)
    base_slippage_bps: int = 25             # Lower base slippage on $50k+ pools (0.25%)
    swap_fee_bps: int = 25                  # Low-fee DEX default (Raydium/Orca/Meteora = 0.25%)
    high_fee_dex_bps: int = 100             # Pump.fun / PumpSwap / Moonshot = 1.00%
    max_roundtrip_cost_pct: float = 2.0     # Steers onto Raydium/Orca/Meteora (~1.0% RT); blocks 2%+ Pump.fun churn
    solana_network_fee_usd: float = 0.01    # Direct RPC + dynamic local priority fee (no bot cut)

    # Automated exit rules (v2: Partial TP + Breakeven Lock + Liquidity Guard + Stall Exit)
    stop_loss_pct: float = 0.22             # Hard stop at -22%
    breakeven_activation_pct: float = 0.22  # Once +22% up, lock stop at breakeven + fees
    breakeven_buffer_pct: float = 0.03      # +3% above entry covers round-trip fees + slippage
    partial_tp1_pct: float = 0.40           # TP1: sell 50% at +40% to de-risk early
    partial_tp1_sell_fraction: float = 0.50 # Sell half, keep half as moonbag
    take_profit_pct: float = 1.00           # TP2: full moonbag exit at +100% (2x)
    trailing_stop_activation_pct: float = 0.28  # Activate trailing stop at +28%
    trailing_stop_distance_pct: float = 0.16    # Wider 16% trail below peak to avoid wicks
    liquidity_drop_exit_pct: float = 0.30   # Emergency rug-guard exit if LP drops >=30% from peak
    stall_exit_minutes: float = 45.0        # Let trades breathe (raised from 12m -> 45m)
    stall_max_pnl_pct: float = -0.005       # Never stall-exit a slightly green trade into fees
    stall_volume_decay_ratio: float = 0.15  # Only exit if 5m volume collapses to <=15% of entry
    smart_exit_min_hold_minutes: float = 15.0  # Ignore flip-bot sells inside first 15m
    smart_exit_min_pnl_pct: float = 0.04    # Only exit early on whale sell if past fee hurdle (+4%) or down <=-8%
    max_hold_minutes: int = 180             # Time stop: exit stagnant bags after 3h
    swing_max_hold_minutes: int = 1440      # 24h max hold for 1h swing strategies (capital rotation)


@dataclass(frozen=True)
class AppConfig:
    starting_bankroll_usd: float = field(
        default_factory=lambda: float(os.getenv("STARTING_BANKROLL_USD", "100.0"))
    )
    poll_interval_seconds: int = field(
        default_factory=lambda: max(20, int(os.getenv("POLL_INTERVAL_SECONDS", "35")))
    )
    fast_exit_interval_seconds: int = field(
        default_factory=lambda: max(5, int(os.getenv("FAST_EXIT_INTERVAL_SECONDS", "8")))
    )
    x_bearer_token: str = field(
        default_factory=lambda: os.getenv("X_BEARER_TOKEN", "").strip()
    )
    helius_api_key: str = field(
        default_factory=lambda: os.getenv("HELIUS_API_KEY", "").strip()
    )
    solana_rpc_url: str = field(
        default_factory=lambda: os.getenv(
            "SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com"
        ).strip()
        or "https://api.mainnet-beta.solana.com"
    )
    db_path: Path = DATA_DIR / "paper_trading.db"
    wallets_path: Path = DATA_DIR / "smart_wallets.json"
    dashboard_host: str = field(
        default_factory=lambda: os.getenv("DASHBOARD_HOST", "127.0.0.1")
    )
    dashboard_port: int = field(
        default_factory=lambda: int(os.getenv("PORT") or os.getenv("DASHBOARD_PORT", "8787"))
    )
    risk: RiskConfig = field(default_factory=RiskConfig)


CONFIG = AppConfig()
