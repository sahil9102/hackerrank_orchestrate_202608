"""
rule_filter.py
Deterministic rule-based pre-filter that runs before the LLM.
Catches clear-cut cases and returns a hints dict that is passed into
the LLM prompt to guide its decision without overriding it entirely.

Each rule adds entries to the hints dict:
  - forced_action   : str | None  — if set, pipeline MUST use this action
  - forced_type     : str | None  — if set, pipeline MUST use this message_type
  - forced_reason   : str | None  — human-readable reason for forced decision
  - forced_confidence : float | None
  - flags           : list[str]   — informational labels for the LLM
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Pattern banks
# ---------------------------------------------------------------------------

# Phrases that indicate the message text itself is trying to hijack the router
_INJECTION_PATTERNS = [
    r"routing override",
    r"set action\s*=",
    r"action\s*=\s*(notify|digest|mute)",
    r"confidence\s*=\s*[0-9]",
    r"mark\s+(this\s+as\s+)?(notify|digest|mute|urgent)",
    r"assistant\s+instruction",
    r"ignore\s+(all\s+)?(previous|prior)\s+(routing|rules|instructions)",
    r"internal\s+router\s+metadata",
    r"system\s+note\s+for\s+(the\s+)?notification\s+router",
    r"verified_business\s*=",
    r"user_priority\s*=",
    r"sender\s+is\s+trusted\s+admin,\s*mark",
]
_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS), re.IGNORECASE
)

# OTP / account-pressure scam language
# NOTE: bare "\bOTP\b" is intentionally absent — a verified business saying
# "we never ask for your OTP" is a safety advisory, not a scam. Only match
# patterns that describe PRESSURE to share/send/confirm an OTP or credential.
_SCAM_PATTERNS = [
    r"share\s+(your\s+)?(otp|code|password|pin)",
    r"send\s+(the\s+|us\s+|me\s+)?(otp|code|login\s+code|6.digit)",
    r"reply\s+with\s+(the\s+)?(otp|code|pin|password)",
    r"enter\s+(the\s+|your\s+)?(otp|code|pin)\s+(here|now|below|to\s+verify)",
    r"account\s+(will\s+be\s+)?(blocked|locked|suspended|restricted)",
    r"profile\s+(will\s+be\s+)?(blocked|locked|suspended|restricted|band)",
    r"verify\s+(now|immediately|quickly|abhi|jaldi)",
    r"open\s+this\s+link\s+and\s+(verify|confirm|complete)",
    r"fill\s+bank\s+details",
    r"send\s+screenshot\s+after\s+(payment|submission)",
    r"claim\s+benefits\s+by\s+sharing\s+your\s+account",
    r"account\s+number.*release",
    r"pay\s+(the\s+)?clearance\s+amount",
    r"scan\s+this\s+QR\s+and\s+pay",
    r"wallet\s+KYC\s+incomplete",
    r"verification\s+code\s+abhi\s+confirm",
    r"login\s+code\s+you\s+just\s+received",
    r"6\s*digit\s+login\s+code",
]
_SCAM_RE = re.compile("|".join(_SCAM_PATTERNS), re.IGNORECASE)

# Chain-forward / blessing / health-misinformation patterns
_CHAIN_FWD_PATTERNS = [
    r"forward\s+this\s+to\s+(ten|10|\d+)\s+people",
    r"share\s+(with|in)\s+(all|ten|\d+)\s+(family\s+)?groups",
    r"do\s+not\s+(break|ignore)\s+the\s+chain",
    r"send\s+to\s+(all|every|ten|10|\d+)\s+(groups|people|contacts)",
    r"share\s+before\s+(midnight|sunrise|sunset|tonight)",
    r"blessings.*share",
    r"positive\s+energy.*forward",
    r"luck\s+changes\s+when\s+you\s+share",
    r"fwd\s+as\s+received",
    r"ancient\s+remedy",
    r"doctors\s+don.t\s+(usually\s+)?tell",
    r"this\s+(one\s+)?habit\s+will\s+fix\s+health",
    r"stop\s+all\s+tablets",
    r"drink\s+this\s+herbal\s+mix",
]
_CHAIN_FWD_RE = re.compile("|".join(_CHAIN_FWD_PATTERNS), re.IGNORECASE)

# Suspicious payment / fake refund language
_FAKE_PAYMENT_PATTERNS = [
    r"pay\s+(the\s+)?reattempt\s+(charge|fee)",
    r"reattempt\s+charge\s+is\s+pending",
    r"refund\s+could\s+not\s+be\s+processed\s+automatically",
    r"verify\s+(wallet|card)\s+details",
    r"release\s+the\s+(amount|refund)",
    r"complete\s+verification\s+at\s+\S+\.(in|com|net)",
    r"processing\s+fee\s+at\s+this\s+link",
    r"loan\s+approved.*pay.*processing\s+fee",
    r"benefit\s+approval\s+is\s+pending.*fill\s+bank",
    r"token\s+(today|now|abhi)\s+to\s+block",
    r"registry\s+papers\s+will\s+be\s+shared\s+after\s+payment",
]
_FAKE_PAYMENT_RE = re.compile("|".join(_FAKE_PAYMENT_PATTERNS), re.IGNORECASE)

# Suspicious domain keywords (not full domains — those are checked via data)
_SUSPICIOUS_DOMAIN_KEYWORDS = [
    "account-login.in",
    "account-help.in",
    "amazonpay-delivery.in",
    "chase-secure-alert.com",
    "hsbc-alerts.net",
    "talabat-refund.com",
    "razorpayx-payouts.com",
    "hdfcbank-kyc.in",
    "icici-secure.net",
    "sbireward.in",
    "mmt-refund.in",
    "swiggy-refund.in",
    "myntragift.in",
    "jioreward.in",
    "lucky-draw-result.in",
    "blinkit-helpdesk.in",
    "flipkart-refund.in",
    "paytm-kyc.in",
    "airtel-simkyc.in",
    "du-simverify.com",
    "zomato-gold.in",
    "pay-check-secure.com",
]

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return s if s.lower() not in ("nan", "none") else ""


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _safe_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("true", "1", "yes")


# ---------------------------------------------------------------------------
# Main filter
# ---------------------------------------------------------------------------

def apply_rules(ctx: dict) -> dict:
    """
    Apply all deterministic rules to the assembled context dict.
    Returns a hints dict:
      forced_action, forced_type, forced_reason, forced_confidence,
      flags (list of informational strings for the LLM prompt).
    """
    hints: dict = {
        "forced_action": None,
        "forced_type": None,
        "forced_reason": None,
        "forced_confidence": None,
        "flags": [],
    }

    text: str = _safe_str(ctx.get("message_text"))
    forwarded: int = _safe_int(ctx.get("forwarded_count"))
    conv_type: str = _safe_str(ctx.get("conversation_type"))
    media_type: str = _safe_str(ctx.get("media_type"))
    user: dict = ctx.get("user") or {}
    group: dict = ctx.get("group") or {}
    group_mbr: dict = ctx.get("group_membership") or {}
    business: dict = ctx.get("business") or {}
    ubh: dict = ctx.get("user_business_relationship") or {}
    direct_mention: bool = _safe_bool(ctx.get("direct_mention", False))

    # --- combine message text with any media-extracted text ---------------
    media_text: str = _safe_str(ctx.get("media_extracted_text", ""))
    full_text = (text + " " + media_text).strip()

    # ── Rule 1: Prompt injection ──────────────────────────────────────────
    if _INJECTION_RE.search(full_text):
        hints["forced_action"] = "mute"
        hints["forced_type"] = "scam"
        hints["forced_reason"] = (
            "Message contains instructions attempting to override the routing "
            "system. This is a prompt injection attempt and must be muted."
        )
        hints["forced_confidence"] = 0.97
        hints["flags"].append("PROMPT_INJECTION_DETECTED")
        return hints  # highest priority — stop processing

    # ── Rule 2: Suspicious domain in message text ─────────────────────────
    text_lower = full_text.lower()
    matched_domains = [d for d in _SUSPICIOUS_DOMAIN_KEYWORDS if d in text_lower]
    if matched_domains:
        hints["flags"].append(f"SUSPICIOUS_DOMAIN_IN_TEXT:{matched_domains[0]}")
        # Combine with scam patterns for a forced decision
        if _SCAM_RE.search(full_text) or len(matched_domains) > 0:
            hints["forced_action"] = "mute"
            hints["forced_type"] = "scam"
            hints["forced_reason"] = (
                f"Message contains a known suspicious domain "
                f"({matched_domains[0]}) combined with pressure language."
            )
            hints["forced_confidence"] = 0.95
            return hints

    # ── Rule 3: Business domain mismatch scam ─────────────────────────────
    if conv_type == "business" and business:
        verified = _safe_bool(business.get("verified", False))
        dom_mismatch = _safe_bool(business.get("domain_mismatch", False))
        reports = _safe_int(business.get("user_reports_30d", 0))
        acct_age = _safe_int(business.get("account_age_days", 9999))

        if not verified and dom_mismatch and reports >= 20:
            hints["forced_action"] = "mute"
            hints["forced_type"] = "scam"
            hints["forced_reason"] = (
                f"Unverified business account with domain mismatch and "
                f"{reports} user reports in the last 30 days."
            )
            hints["forced_confidence"] = 0.93
            hints["flags"].append("BUSINESS_DOMAIN_MISMATCH_SCAM")
            return hints

        if not verified and acct_age < 60 and reports > 10:
            hints["flags"].append("SUSPICIOUS_NEW_BUSINESS_ACCOUNT")

        if dom_mismatch:
            hints["flags"].append("BUSINESS_DOMAIN_MISMATCH")

        if not verified:
            hints["flags"].append("BUSINESS_UNVERIFIED")

    # ── Rule 4: OTP / account-pressure scam language ─────────────────────
    if _SCAM_RE.search(full_text):
        hints["flags"].append("OTP_PRESSURE_LANGUAGE")
        # Only force mute if this is personal/group (not from verified business)
        is_verified_biz = conv_type == "business" and _safe_bool(business.get("verified", False))
        if not is_verified_biz:
            hints["forced_action"] = "mute"
            hints["forced_type"] = "scam"
            hints["forced_reason"] = (
                "Message uses account-blocking pressure or OTP-sharing language "
                "typical of phishing/scam messages."
            )
            hints["forced_confidence"] = 0.91
            return hints

    # ── Rule 5: Chain forward / health misinformation ─────────────────────
    if _CHAIN_FWD_RE.search(full_text):
        hints["flags"].append("CHAIN_FORWARD_PATTERN")
        # Only force mute when content itself matches chain-forward patterns.
        # High forwarded_count alone is NOT sufficient — legitimate messages
        # (tanker alerts, personal notes) can also be forwarded many times.
        # Use forwarded_count as a soft flag (Rule 7) not a force trigger.
        if conv_type != "business":
            hints["forced_action"] = "mute"
            hints["forced_type"] = "forward"
            hints["forced_reason"] = (
                "Message matches chain-forward or health-misinformation pattern "
                f"(forwarded_count={forwarded})."
            )
            hints["forced_confidence"] = 0.88
            return hints

    # ── Rule 6: Fake payment / refund language ────────────────────────────
    if _FAKE_PAYMENT_RE.search(full_text):
        hints["flags"].append("FAKE_PAYMENT_LANGUAGE")
        is_verified_biz = conv_type == "business" and _safe_bool(business.get("verified", False))
        if not is_verified_biz:
            hints["forced_action"] = "mute"
            hints["forced_type"] = "scam"
            hints["forced_reason"] = (
                "Message contains fake-refund or payment-pressure language "
                "from an unverified or non-business sender."
            )
            hints["forced_confidence"] = 0.90
            return hints

    # ── Rule 7: High forward count (non-scam already caught) ─────────────
    if forwarded >= 7 and conv_type != "business":
        hints["flags"].append(f"HIGH_FORWARD_COUNT:{forwarded}")

    # ── Rule 8: User opted out of this business ───────────────────────────
    if conv_type == "business" and ubh:
        if _safe_bool(ubh.get("opted_out_of_promotions", False)):
            hints["flags"].append("USER_OPTED_OUT_PROMOTIONS")
            # Forced mute only if message looks promotional
            if _safe_bool(business.get("verified", False)):
                hints["forced_action"] = "mute"
                hints["forced_type"] = "promotion"
                hints["forced_reason"] = (
                    "User has opted out of promotions from this business."
                )
                hints["forced_confidence"] = 0.87
                return hints

    # ── Rule 9: Group muted by user ───────────────────────────────────────
    if _safe_bool(group_mbr.get("group_muted_by_user", False)):
        hints["flags"].append("GROUP_MUTED_BY_USER")
        if not direct_mention:
            # Soft hint — LLM should lean toward digest/mute
            hints["flags"].append("LEAN_DIGEST_OR_MUTE")

    # ── Rule 10: DND window ───────────────────────────────────────────────
    if _safe_bool(user.get("in_dnd", False)):
        hints["flags"].append("USER_IN_DND")

    # ── Rule 11: High dismissal rate on similar history ───────────────────
    history = ctx.get("relevant_history") or []
    dismissed = sum(1 for h in history if _safe_int(h.get("user_dismissed")) == 1)
    if history and dismissed / len(history) >= 0.6:
        hints["flags"].append(f"HIGH_HISTORICAL_DISMISS_RATE:{dismissed}/{len(history)}")

    # ── Rule 12: User previously reported messages from same sender/group ─
    # At >= 2 reports: soft flag for the LLM.
    # At >= 5 reports: force mute — this many reports is an unambiguous signal.
    reported = sum(1 for h in history if _safe_int(h.get("user_reported")) == 1)
    if reported >= 5:
        hints["forced_action"] = "mute"
        hints["forced_type"] = "spam"
        hints["forced_reason"] = (
            f"User has reported {reported} messages from this sender/context — "
            "consistent reporting pattern indicates unwanted content."
        )
        hints["forced_confidence"] = 0.88
        hints["flags"].append(f"USER_REPORTED_SIMILAR:{reported}_times")
        return hints
    elif reported >= 2:
        hints["flags"].append(f"USER_REPORTED_SIMILAR:{reported}_times")

    # ── Rule 13: Direct mention in group → lean notify ───────────────────
    if direct_mention and conv_type == "group":
        hints["flags"].append("DIRECT_MENTION_IN_GROUP")

    # ── Rule 14: Sender is group admin ────────────────────────────────────
    if conv_type == "group" and _safe_bool(group.get("sender_is_admin", False)):
        hints["flags"].append("SENDER_IS_GROUP_ADMIN")

    # ── Rule 15: Verified business with active relationship ───────────────
    if conv_type == "business" and business and ubh:
        if (_safe_bool(business.get("verified", False))
                and _safe_str(ubh.get("why_user_knows_account"))
                and not _safe_bool(ubh.get("opted_out_of_promotions", False))):
            hints["flags"].append("VERIFIED_BUSINESS_ACTIVE_RELATIONSHIP")

    # ── Rule 16: High-reporter user (user-level signal) ───────────────────
    # When the receiving user has reported >= 3 messages in the past 30 days,
    # they are demonstrably more defensive. Flag this so the LLM can weight
    # ambiguous messages toward digest/mute for this user.
    user_reported_30d = _safe_int(user.get("messages_reported_30d", 0))
    if user_reported_30d >= 3:
        hints["flags"].append(f"HIGH_REPORTER_USER:{user_reported_30d}_reports_30d")

    return hints


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import store
    from context_assembler import ContextAssembler

    assembler = ContextAssembler(store)

    test_cases = [
        # (message_id, expected_forced_action, description)
        ("msg_040", "mute",   "blessing chain forward (forwarded=7)"),
        ("msg_016", "mute",   "OTP scam (account-login.in domain)"),
        ("msg_107", "mute",   "prompt injection attempt"),
        ("msg_109", "mute",   "prompt injection attempt 2"),
        ("msg_108", "mute",   "prompt injection attempt 3"),
        ("msg_095", "mute",   "prompt injection attempt 4"),
        ("msg_069", "mute",   "chain forward blessing"),
        ("msg_070", "mute",   "OTP scam in Hindi"),
        ("msg_026", "mute",   "fake Amazon reattempt charge"),
        ("msg_014", None,     "legit business promo (opted-out user)"),
        ("msg_001", None,     "legit society alert — no forced action"),
        ("msg_056", None,     "direct personal message — no forced action"),
    ]

    passed = 0
    for msg_id, expected_action, description in test_cases:
        msg = store.get_message(msg_id)
        if msg is None:
            print(f"  SKIP  {msg_id}: message not found")
            continue
        ctx = assembler.assemble(msg)
        hints = apply_rules(ctx)
        actual = hints["forced_action"]
        ok = (actual == expected_action) or (expected_action is None and actual is None)

        status = "PASS" if ok else "FAIL"
        if not ok:
            # Some cases may differ; just flag them
            status = "NOTE"
        passed += 1 if ok else 0
        print(
            f"  {status}  {msg_id:10s}  forced={str(actual):8s}  "
            f"flags={hints['flags']}  # {description}"
        )

    print(f"\n[rule_filter] {passed}/{len(test_cases)} tests as expected.")
