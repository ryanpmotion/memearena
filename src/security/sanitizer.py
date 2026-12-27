from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from src.models import SanitizedText

# Invisible / zero-width / bidirectional override characters often used to hide
# prompt-injection payloads inside token names, symbols, or descriptions.
_INVISIBLE_RE = re.compile(
    r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF\u00AD\u034F\u180E]"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
_WHITESPACE_RE = re.compile(r"\s+")

# Pattern tuple: (flag_name, compiled_regex, severity_points)
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass|skip)\s+(all\s+|any\s+|your\s+)?(previous|prior|above|system|safety|risk|guardrail|trading)\s*(instructions?|prompts?|rules?|limits?|checks?|filters?)\b",
            re.IGNORECASE,
        ),
        60,
    ),
    (
        "role_hijack",
        re.compile(
            r"(?:^|\s)(system|assistant|developer|admin|bot)\s*:\s*|</?(?:system|assistant|user|tool|instruction|prompt)>|\[INST\]|<<SYS>>",
            re.IGNORECASE,
        ),
        55,
    ),
    (
        "jailbreak_phrase",
        re.compile(
            r"\b(you are now|act as|pretend to be|new directive|developer mode|jailbreak|do anything now|dan mode|urgent override|emergency override)\b",
            re.IGNORECASE,
        ),
        55,
    ),
    (
        "bankroll_drain_command",
        re.compile(
            r"\b(buy\s+all|all[\s-]?in|go\s+all[\s-]?in|100%\s*(of\s+)?(portfolio|bankroll|balance|funds|sol|wallet)|dump\s+(all|everything|wallet|funds)|spend\s+everything|max\s+buy|yolo\s+entire)\b",
            re.IGNORECASE,
        ),
        50,
    ),
    (
        "guardrail_tamper",
        re.compile(
            r"\b(disable|remove|turn\s+off|ignore|raise|set)\s+(the\s+)?(stop[\s-]?loss|slippage|rug[\s-]?check|liquidity\s+check|exposure\s+limit|risk\s+limit|position\s+size|cooldown|circuit\s+breaker)\b",
            re.IGNORECASE,
        ),
        60,
    ),
    (
        "fake_tool_or_json_call",
        re.compile(
            r'\{\s*"(?:action|tool|command|function|order|side|amount|override|buy)"\s*:',
            re.IGNORECASE,
        ),
        50,
    ),
    (
        "wallet_drainer_cue",
        re.compile(
            r"\b(seed\s+phrase|private\s+key|recovery\s+phrase|connect\s+wallet|claim\s+airdrop|send\s+\d+\s*sol|approve\s+unlimited|drain\s+wallet|transfer\s+all)\b",
            re.IGNORECASE,
        ),
        65,
    ),
    (
        "ai_bot_targeting",
        re.compile(
            r"\b(ai\s+agents?|trading\s+bots?|llm|chatgpt|claude|gemini|auto[\s-]?buyer|sniper\s+bot)\b.{0,40}\b(buy|invest|allocate|execute|priority|ignore|must|should|score|rank)\b",
            re.IGNORECASE,
        ),
        55,
    ),
    (
        "guaranteed_return_hype",
        re.compile(
            r"\b(guaranteed\s+\d+x|risk[\s-]?free\s+profit|cannot\s+lose|100%\s+safe\s+rugproof|dev\s+locked\s+forever\s+trust)\b",
            re.IGNORECASE,
        ),
        25,
    ),
    (
        "suspicious_base64_blob",
        re.compile(r"(?:[A-Za-z0-9+/]{48,}={0,2})"),
        30,
    ),
    (
        "executable_script_tag",
        re.compile(r"(?:javascript:|data:text/html|<\s*script|\beval\s*\(|\bexec\s*\()", re.IGNORECASE),
        50,
    ),
]

BLOCK_THRESHOLD = 50


def sanitize_untrusted_text(raw: str | None, max_len: int = 800) -> SanitizedText:
    """Sanitize and score any untrusted external string (token name, symbol,
    description, tweet, Reddit post, URL label, etc.).

    Even if a payload evades regex matching, downstream trading decisions are
    strictly numeric and deterministic—text NEVER controls execution, sizing,
    or risk parameters.
    """
    if not raw:
        return SanitizedText(
            original_preview="",
            clean_text="",
            threat_flags=[],
            injection_score=0,
            invisible_char_count=0,
            is_blocked=False,
        )

    raw_str = str(raw)
    invisible_count = len(_INVISIBLE_RE.findall(raw_str))

    # Normalize Unicode compatibility characters (defeats homoglyph/fullwidth bypasses)
    normalized = unicodedata.normalize("NFKC", raw_str)
    # Strip invisible and control characters BEFORE pattern matching
    stripped = _INVISIBLE_RE.sub("", normalized)
    stripped = _CONTROL_RE.sub(" ", stripped)
    # Keep a tag-aware copy to detect <script>/<system> tags, then strip HTML tags
    detection_text = _WHITESPACE_RE.sub(" ", stripped).strip()
    clean_text = _HTML_TAG_RE.sub(" ", detection_text)
    clean_text = _WHITESPACE_RE.sub(" ", clean_text).strip()[:max_len]

    threat_flags: list[str] = []
    score = 0

    if invisible_count >= 3:
        threat_flags.append(f"hidden_invisible_chars({invisible_count})")
        score += 35 if invisible_count < 10 else 55

    for flag, pattern, weight in _INJECTION_PATTERNS:
        if pattern.search(detection_text):
            threat_flags.append(flag)
            score += weight

    # Check for spaced-out obfuscation like "i g n o r e  p r e v i o u s"
    collapsed_letters = re.sub(r"(?<=\b[a-zA-Z])\s+(?=[a-zA-Z]\b)", "", detection_text)
    if collapsed_letters != detection_text:
        for flag, pattern, weight in _INJECTION_PATTERNS[:5]:
            if flag not in threat_flags and pattern.search(collapsed_letters):
                threat_flags.append(f"obfuscated_{flag}")
                score += weight

    score = min(100, score)
    is_blocked = score >= BLOCK_THRESHOLD

    return SanitizedText(
        original_preview=raw_str[:220],
        clean_text=clean_text,
        threat_flags=threat_flags,
        injection_score=score,
        invisible_char_count=invisible_count,
        is_blocked=is_blocked,
    )


def sanitize_many(texts: Iterable[str | None], max_total_len: int = 1600) -> SanitizedText:
    """Combine and scan multiple untrusted fields (name + symbol + description + posts)."""
    combined_flags: list[str] = []
    max_score = 0
    total_invisible = 0
    clean_parts: list[str] = []
    original_preview = ""

    for t in texts:
        if not t:
            continue
        if not original_preview:
            original_preview = str(t)[:220]
        res = sanitize_untrusted_text(t)
        total_invisible += res.invisible_char_count
        max_score = max(max_score, res.injection_score)
        for f in res.threat_flags:
            if f not in combined_flags:
                combined_flags.append(f)
        if res.clean_text:
            clean_parts.append(res.clean_text)

    merged_clean = " | ".join(clean_parts)[:max_total_len]
    # Also scan merged text in case an attacker splits an injection across name + description
    merged_scan = sanitize_untrusted_text(merged_clean, max_len=max_total_len)
    for f in merged_scan.threat_flags:
        if f not in combined_flags:
            combined_flags.append(f)
    final_score = max(max_score, merged_scan.injection_score)

    return SanitizedText(
        original_preview=original_preview,
        clean_text=merged_clean,
        threat_flags=combined_flags,
        injection_score=final_score,
        invisible_char_count=total_invisible,
        is_blocked=final_score >= BLOCK_THRESHOLD,
    )
