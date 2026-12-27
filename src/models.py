from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenMarketData:
    mint: str
    symbol: str
    name: str
    pair_address: str = ""
    dex_id: str = ""
    price_usd: float = 0.0
    liquidity_usd: float = 0.0
    market_cap_usd: float = 0.0
    volume_5m_usd: float = 0.0
    volume_1h_usd: float = 0.0
    volume_24h_usd: float = 0.0
    buys_5m: int = 0
    sells_5m: int = 0
    buys_1h: int = 0
    sells_1h: int = 0
    price_change_5m_pct: float = 0.0
    price_change_1h_pct: float = 0.0
    pair_age_minutes: float = 0.0
    description: str = ""
    urls: list[str] = field(default_factory=list)
    socials: list[dict[str, Any]] = field(default_factory=list)
    url: str = ""


@dataclass
class RugCheckReport:
    mint: str
    available: bool = False
    error: str = ""
    score: int = 999999
    risk_level: str = "UNKNOWN"
    mint_authority_active: bool = True
    freeze_authority_active: bool = True
    top10_holders_pct: float = 100.0
    single_holder_pct: float = 100.0
    lp_locked_pct: float = 0.0
    risks: list[str] = field(default_factory=list)


@dataclass
class SanitizedText:
    original_preview: str
    clean_text: str
    threat_flags: list[str] = field(default_factory=list)
    injection_score: int = 0
    invisible_char_count: int = 0
    is_blocked: bool = False


@dataclass
class StrategySignal:
    strategy: str  # "social_media" | "smart_money"
    mint: str
    symbol: str
    name: str
    side: str  # "BUY" | "SELL"
    confidence: float  # 0.0 to 1.0
    source: str
    reason: str
    market: TokenMarketData
    untrusted_texts: list[str] = field(default_factory=list)
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardrailDecision:
    approved: bool
    adjusted_size_usd: float
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    sanitized: SanitizedText | None = None
    rug_report: RugCheckReport | None = None
