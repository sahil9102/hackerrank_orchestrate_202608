"""
evidence_selector.py
Maps the LLM's routing rationale back to real historical message_ids
from message_history.csv.

Strategy:
  1. Narrow the candidate pool to the same user's history
  2. Further narrow by same sender/group/business where possible
  3. Score each candidate by keyword overlap with the LLM's evidence_hints
     and by the user's actual interaction event (dismissed/reported/opened)
  4. Return the top-N message_ids (semicolon-separated), or "none"
"""

from __future__ import annotations

import re
from typing import Any

from data_loader import DataStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(v: Any, default: str = "") -> str:
    if v is None:
        return default
    s = str(v).strip()
    return s if s.lower() not in ("nan", "none", "") else default


def _int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _tokenize(text: str) -> set[str]:
    """Lower-case word tokens, length >= 3, excluding stop words."""
    _STOP = {
        "the", "and", "for", "you", "your", "this", "that", "with",
        "will", "are", "was", "has", "have", "not", "but", "our",
        "from", "into", "its", "been", "more", "than", "also",
        "please", "can", "may", "now", "just", "only", "any",
        "some", "all", "one", "get", "use", "dear", "tap", "below",
        "view", "details", "reply", "stop", "team", "customer",
    }
    tokens = set(re.findall(r"[a-z]{3,}", text.lower()))
    return tokens - _STOP


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_candidate(
    candidate: dict,
    event: dict | None,
    incoming_msg: dict,
    evidence_hints: str,
    action: str,
) -> float:
    """
    Score a historical message as evidence for the routing decision.
    Returns a float; higher = better evidence.
    """
    score = 0.0

    # ── Keyword overlap between hint text and historical message text ──
    hint_tokens = _tokenize(evidence_hints)
    hist_tokens = _tokenize(_safe(candidate.get("message_text")))
    inc_tokens = _tokenize(_safe(incoming_msg.get("message_text")))

    if hint_tokens and hist_tokens:
        overlap = len(hint_tokens & hist_tokens) / max(len(hint_tokens), 1)
        score += overlap * 3.0

    # Similarity between incoming and historical message text
    if inc_tokens and hist_tokens:
        sim = len(inc_tokens & hist_tokens) / max(len(inc_tokens | hist_tokens), 1)
        score += sim * 2.0

    # ── User interaction events on this historical message ──
    if event:
        opened = _int(event.get("message_opened"))
        replied = _int(event.get("message_replied"))
        dismissed = _int(event.get("notification_dismissed"))
        muted = _int(event.get("muted_after_message"))
        reported = _int(event.get("message_reported"))

        if action == "mute":
            # Evidence for mute: user dismissed / muted / reported this before
            score += dismissed * 1.5
            score += muted * 2.0
            score += reported * 2.5
        elif action == "notify":
            # Evidence for notify: user opened and replied quickly
            score += opened * 1.0
            score += replied * 1.5
        else:  # digest
            score += opened * 0.5

    # ── Same sender/group/business bonus ──
    inc_sender = _safe(incoming_msg.get("sender_user_id"))
    inc_group = _safe(incoming_msg.get("group_id"))
    inc_biz = _safe(incoming_msg.get("business_id"))

    if inc_sender and _safe(candidate.get("sender_user_id")) == inc_sender:
        score += 1.5
    if inc_group and _safe(candidate.get("group_id")) == inc_group:
        score += 1.0
    if inc_biz and _safe(candidate.get("business_id")) == inc_biz:
        score += 2.0

    # ── Forwarded count similarity ──
    inc_fwd = _int(incoming_msg.get("forwarded_count"))
    hist_fwd = _int(candidate.get("forwarded_count"))
    if inc_fwd >= 5 and hist_fwd >= 5:
        score += 0.5

    return score


# ---------------------------------------------------------------------------
# Public EvidenceSelector class
# ---------------------------------------------------------------------------

class EvidenceSelector:
    def __init__(self, ds: DataStore, top_n: int = 3, min_score: float = 1.0):
        self.ds = ds
        self.top_n = top_n
        self.min_score = min_score

    def select(
        self,
        incoming_msg: dict,
        action: str,
        evidence_hints: str,
    ) -> str:
        """
        Return semicolon-separated historical message_ids that support
        the routing decision, or "none".

        Args:
            incoming_msg : raw row from messages.csv
            action       : the routing decision (notify/digest/mute)
            evidence_hints : the free-text hint returned by the LLM
        """
        ds = self.ds
        user_id = _safe(incoming_msg.get("user_id"))

        if not user_id:
            return "none"

        # Candidate pool: all historical messages for this user
        candidates = ds.get_user_history(user_id, limit=50)

        if not candidates:
            return "none"

        # Score every candidate
        scored: list[tuple[float, str]] = []
        for cand in candidates:
            mid = _safe(cand.get("message_id"))
            event = ds.get_event(user_id, mid)
            s = _score_candidate(
                cand, event, incoming_msg, evidence_hints or "", action
            )
            if s >= self.min_score:
                scored.append((s, mid))

        if not scored:
            return "none"

        # Sort descending, take top_n
        scored.sort(key=lambda x: x[0], reverse=True)
        top_ids = [mid for _, mid in scored[: self.top_n]]

        return ";".join(top_ids) if top_ids else "none"


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import store
    from context_assembler import ContextAssembler
    from rule_filter import apply_rules

    assembler = ContextAssembler(store)
    selector = EvidenceSelector(store)

    test_cases = [
        # (msg_id, action, evidence_hint, description)
        (
            "msg_024",
            "mute",
            "user previously dismissed similar shopping offer promotions from this business",
            "Flipkart repeated promo — u_007 history should show dismissed Flipkart msgs",
        ),
        (
            "msg_001",
            "notify",
            "trusted admin sent urgent water tanker update in society group",
            "Society tanker alert — should find similar admin water alerts in history",
        ),
        (
            "msg_016",
            "mute",
            "user dismissed and reported similar OTP scam messages before",
            "OTP scam — should find prior OTP scam messages in u_005 history",
        ),
        (
            "msg_088",
            "digest",
            "trusted sender in marketplace group, no urgency signal",
            "Voice note in group — should find related group messages",
        ),
    ]

    print("Evidence selector smoke test:")
    for msg_id, action, hint, description in test_cases:
        msg = store.get_message(msg_id)
        if not msg:
            print(f"  SKIP {msg_id}: not found")
            continue
        evidence_ids = selector.select(msg, action, hint)
        has_evidence = evidence_ids != "none"
        print(
            f"  {msg_id}  action={action}  evidence={'YES' if has_evidence else 'none'}"
            f"  ids={evidence_ids[:60]}  # {description[:50]}"
        )

    # Verify return format
    msg = store.get_message("msg_001")
    result = selector.select(msg, "notify", "water tanker alert")
    assert result == "none" or all(
        mid.startswith("message_") for mid in result.split(";")
    ), f"Unexpected format: {result}"
    print("\n[evidence_selector] Format validation passed.")
    print("[evidence_selector] Smoke test complete.")
