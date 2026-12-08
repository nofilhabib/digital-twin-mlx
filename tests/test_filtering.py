"""Tests for regex semantic filtering, artifact stripping, PII redaction, and style rules."""

from __future__ import annotations

from digital_twin.filtering import (
    FilterStats,
    PersonaPolicy,
    PersonaStylePipeline,
    SemanticFilter,
    StyleEnforcer,
    clean_apple_artifacts,
)
from digital_twin.synthetic_db import encode_streamtyped_blob


def test_clean_apple_artifacts_binary_and_text() -> None:
    blob = encode_streamtyped_blob("  Checking\u200b latency\x07 metrics  ")
    assert clean_apple_artifacts(blob) == "Checking latency metrics"

    legacy = "streamtyped@String+$hello worldNSDictionary__kIMPartiI\x01"
    assert clean_apple_artifacts(legacy) == "hello world"
    assert clean_apple_artifacts(None) == ""


def test_semantic_filter_word_boundary_accuracy_and_pii_redaction() -> None:
    sf = SemanticFilter(PersonaPolicy(redact_pii=True))
    stats = FilterStats()

    # Should reject apologetic / robotic phrases
    for bad in [
        "Sorry about that delay",
        "my bad, let me check",
        "I apologize for the error",
        "As an AI language model, I cannot assist with that.",
    ]:
        decision = sf.evaluate(bad, stats=stats)
        assert not decision.accepted
        assert decision.reason == "semantic_policy_violation"

    # Should NOT false-positive on substring words like accessory or sorrowful
    good_a = sf.evaluate("grab the accessory cable on desk 2", stats=stats)
    assert good_a.accepted

    good_b = sf.evaluate("sorrowful melody in that track", stats=stats)
    assert good_b.accepted

    # Should redact emails & phone numbers cleanly
    pii = sf.evaluate(
        "Reach out at alice@example.com or +1 555-019-8821 tomorrow", stats=stats
    )
    assert pii.accepted
    assert pii.redactions == 2
    assert "[EMAIL]" in pii.cleaned_text
    assert "[PHONE]" in pii.cleaned_text
    assert "alice@example.com" not in pii.cleaned_text

    # Should reject tapbacks & attachment placeholders
    assert sf.evaluate("\ufffc", stats=stats).reason == "attachment_placeholder"
    assert sf.evaluate('Liked "ping"', stats=stats).reason == "tapback_text"
    assert sf.evaluate("ok", associated_message_type=2001, stats=stats).reason == "tapback_metadata"
    assert stats.total_seen == 10
    assert stats.accepted == 3
    assert stats.total_rejected == 7


def test_style_enforcer_and_trigger_stripping() -> None:
    enforcer = StyleEnforcer(PersonaPolicy(enforce_lowercase=True))
    assert (
        enforcer.strip_trigger_prefix("@twin: Check benchmark status")
        == "Check benchmark status"
    )
    assert enforcer.strip_trigger_prefix("@ASSISTANT summarize logs") == "summarize logs"
    assert enforcer.normalize_output('  "ALL Tests Passed!"  ') == "all tests passed!"

    pipeline = PersonaStylePipeline()
    out = pipeline.process_candidate("  READY FOR DEPLOY  ", is_target_speaker=True)
    assert out.accepted
    assert out.cleaned_text == "ready for deploy"
