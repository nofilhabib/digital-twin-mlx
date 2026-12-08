"""Semantic filtering layer and stylistic enforcement engine for chat ETL & inference."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_STOP_MARKERS: tuple[str, ...] = (
    "NSDictionary",
    "__kIM",
    "NSMutableDictionary",
    "NSData",
    "NSNumber",
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_TRAILING_STREAMTYPED_TAIL_RE = re.compile(r"(?s)iI.{0,2}$")
_WHITESPACE_RE = re.compile(r"\s+")

_TAPBACK_RE = re.compile(
    r'^(?:Liked|Loved|Laughed at|Emphasized|Disliked|Questioned)\s+["\u201c].+["\u201d]$',
    re.IGNORECASE,
)

DEFAULT_DISALLOWED_PATTERNS: tuple[str, ...] = (
    r"\bsorry\b",
    r"\bapologi[sz](?:e|ed|es|ing)\b",
    r"\bmy\s+bad\b",
    r"\bforgive\s+me\b",
    r"\bdidn'?t\s+mean\s+to\b",
    r"\bdon'?t\s+get\s+mad\b",
    r"\bas\s+an\s+ai(?:\s+language\s+model)?\b",
    r"\bi\s+cannot\s+assist\s+with\b",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{6,}\d)(?!\w)")
_URL_RE = re.compile(r"https?://\S+")


def _strip_leading_stream_prefix(cleaned: str) -> str:
    if cleaned and cleaned[0] in {"$", "+"}:
        cleaned = cleaned[1:]
    elif len(cleaned) >= 2 and ord(cleaned[0]) < 32 and cleaned[1] == "$":
        cleaned = cleaned[2:]
    return cleaned.lstrip("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x1f$")


def clean_apple_artifacts(raw: str | bytes | None) -> str:
    """Extracts clean UTF-8 text from plain strings or binary Apple `attributedBody` blobs."""
    if raw is None:
        return ""

    if isinstance(raw, (bytes, bytearray)):
        cleaned = raw.decode("utf-8", errors="ignore")
    else:
        cleaned = raw

    if not cleaned:
        return ""

    if "NSString+" in cleaned:
        cleaned = cleaned.split("NSString+", 1)[-1]
        cleaned = _strip_leading_stream_prefix(cleaned)
    elif "streamtyped@" in cleaned:
        match = re.search(r"[\w]*String[\w]*\+", cleaned)
        if match:
            cleaned = _strip_leading_stream_prefix(cleaned[match.end() :])

    for marker in _STOP_MARKERS:
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0]

    cleaned = _TRAILING_STREAMTYPED_TAIL_RE.sub("", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@dataclass(frozen=True)
class PersonaPolicy:
    """Configurable policy governing semantic filtering and stylistic normalization."""

    persona_name: str = "AssistantTwin"
    enforce_lowercase: bool = True
    redact_pii: bool = True
    redact_urls: bool = False
    min_chars: int = 2
    max_chars: int = 1000
    disallowed_patterns: tuple[str, ...] = DEFAULT_DISALLOWED_PATTERNS
    trigger_prefixes: tuple[str, ...] = ("@twin", "@assistant")


@dataclass
class FilterStats:
    """Telemetry counters emitted across a filtering pass."""

    total_seen: int = 0
    accepted: int = 0
    rejected_empty: int = 0
    rejected_attachment: int = 0
    rejected_tapback: int = 0
    rejected_semantic: int = 0
    rejected_length: int = 0
    pii_redacted: int = 0

    @property
    def total_rejected(self) -> int:
        return (
            self.rejected_empty
            + self.rejected_attachment
            + self.rejected_tapback
            + self.rejected_semantic
            + self.rejected_length
        )


@dataclass(frozen=True)
class FilterDecision:
    """Outcome for a single evaluated message or response candidate."""

    accepted: bool
    cleaned_text: str
    reason: str | None = None
    redactions: int = 0


class SemanticFilter:
    """Regex-based semantic quality gate removing tapbacks, apologetic phrasing, and PII."""

    def __init__(self, policy: PersonaPolicy | None = None) -> None:
        self.policy = policy or PersonaPolicy()
        self._disallowed_regexes: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in self.policy.disallowed_patterns
        )

    def redact_pii(self, text: str) -> tuple[str, int]:
        """Masks emails, phone numbers, and optionally URLs inside freeform message text."""
        count = 0
        updated = text
        updated, n_email = _EMAIL_RE.subn("[EMAIL]", updated)
        count += n_email
        updated, n_phone = _PHONE_RE.subn("[PHONE]", updated)
        count += n_phone
        if self.policy.redact_urls:
            updated, n_url = _URL_RE.subn("[URL]", updated)
            count += n_url
        return updated, count

    def is_tapback(self, text: str) -> bool:
        return bool(_TAPBACK_RE.match(text))

    def matches_disallowed_semantics(self, text: str) -> bool:
        return any(rx.search(text) for rx in self._disallowed_regexes)

    def evaluate(
        self,
        raw_text: str | bytes | None,
        *,
        associated_message_type: int = 0,
        enforce_persona_semantics: bool = True,
        stats: FilterStats | None = None,
    ) -> FilterDecision:
        if stats is not None:
            stats.total_seen += 1

        if associated_message_type != 0:
            if stats is not None:
                stats.rejected_tapback += 1
            return FilterDecision(accepted=False, cleaned_text="", reason="tapback_metadata")

        cleaned = clean_apple_artifacts(raw_text)
        if not cleaned:
            if stats is not None:
                stats.rejected_empty += 1
            return FilterDecision(accepted=False, cleaned_text="", reason="empty")

        if "\ufffc" in cleaned:
            if stats is not None:
                stats.rejected_attachment += 1
            return FilterDecision(accepted=False, cleaned_text="", reason="attachment_placeholder")

        if self.is_tapback(cleaned):
            if stats is not None:
                stats.rejected_tapback += 1
            return FilterDecision(accepted=False, cleaned_text="", reason="tapback_text")

        redactions = 0
        if self.policy.redact_pii:
            cleaned, redactions = self.redact_pii(cleaned)
            if stats is not None and redactions > 0:
                stats.pii_redacted += redactions

        if enforce_persona_semantics and self.matches_disallowed_semantics(cleaned):
            if stats is not None:
                stats.rejected_semantic += 1
            return FilterDecision(
                accepted=False,
                cleaned_text="",
                reason="semantic_policy_violation",
                redactions=redactions,
            )

        if len(cleaned) < self.policy.min_chars or len(cleaned) > self.policy.max_chars:
            if stats is not None:
                stats.rejected_length += 1
            return FilterDecision(
                accepted=False,
                cleaned_text="",
                reason="length_bounds",
                redactions=redactions,
            )

        if stats is not None:
            stats.accepted += 1
        return FilterDecision(
            accepted=True, cleaned_text=cleaned, reason=None, redactions=redactions
        )


class StyleEnforcer:
    """Applies stylistic persona constraints and strips trigger directives from prompt context."""

    def __init__(self, policy: PersonaPolicy | None = None) -> None:
        self.policy = policy or PersonaPolicy()
        escaped = [re.escape(p) for p in self.policy.trigger_prefixes if p]
        self._trigger_re: re.Pattern[str] | None = (
            re.compile(rf"^(?:{'|'.join(escaped)})\b[\s:,-]*", re.IGNORECASE) if escaped else None
        )

    def strip_trigger_prefix(self, text: str) -> str:
        """Removes leading invocation directives so context history cannot self-trigger loops."""
        stripped = text.strip()
        if self._trigger_re is not None:
            stripped = self._trigger_re.sub("", stripped, count=1).strip()
        return stripped

    def normalize_output(self, text: str) -> str:
        """Normalizes whitespace, removes wrapping quotes, and enforces persona casing."""
        cleaned = _WHITESPACE_RE.sub(" ", text).strip()
        if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
            cleaned = cleaned[1:-1].strip()
        if self.policy.enforce_lowercase:
            cleaned = cleaned.lower()
        return cleaned


@dataclass
class PersonaStylePipeline:
    """Combined semantic quality gate and stylistic enforcement engine."""

    policy: PersonaPolicy = field(default_factory=PersonaPolicy)
    semantic_filter: SemanticFilter = field(init=False)
    style_enforcer: StyleEnforcer = field(init=False)

    def __post_init__(self) -> None:
        self.semantic_filter = SemanticFilter(self.policy)
        self.style_enforcer = StyleEnforcer(self.policy)

    def process_candidate(
        self,
        raw_text: str | bytes | None,
        *,
        is_target_speaker: bool,
        associated_message_type: int = 0,
        stats: FilterStats | None = None,
    ) -> FilterDecision:
        decision = self.semantic_filter.evaluate(
            raw_text,
            associated_message_type=associated_message_type,
            enforce_persona_semantics=is_target_speaker,
            stats=stats,
        )
        if not decision.accepted:
            return decision

        normalized = (
            self.style_enforcer.normalize_output(decision.cleaned_text)
            if is_target_speaker
            else decision.cleaned_text
        )
        return FilterDecision(
            accepted=True,
            cleaned_text=normalized,
            reason=None,
            redactions=decision.redactions,
        )
