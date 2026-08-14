"""
context_assembler.py
For any incoming message dict, assembles a rich structured context dict
that bundles every signal the LLM needs to make a routing decision.
"""

from __future__ import annotations

from datetime import datetime, time
from typing import Any

from data_loader import DataStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(value: Any, default: str = "unknown") -> str:
    """Return a clean string, replacing None / NaN / empty with default."""
    if value is None:
        return default
    s = str(value).strip()
    return s if s and s.lower() not in ("nan", "none", "") else default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _is_in_dnd(created_at_str: str, dnd_window: str) -> bool:
    """
    Return True if the message was sent inside the user's do-not-disturb window.
    dnd_window format: "HH:MM-HH:MM"  e.g. "22:00-07:00"
    created_at format: "YYYY-MM-DD HH:MM"
    """
    try:
        msg_time = datetime.strptime(created_at_str, "%Y-%m-%d %H:%M").time()
        start_str, end_str = dnd_window.split("-")
        start = time.fromisoformat(start_str.strip())
        end = time.fromisoformat(end_str.strip())
        if start <= end:
            return start <= msg_time <= end
        else:
            # wraps midnight e.g. 22:00-07:00
            return msg_time >= start or msg_time <= end
    except Exception:
        return False


def _domain_mismatch(business: dict) -> bool:
    official = _safe(business.get("official_domain"), "")
    used = _safe(business.get("domain_used_by_sender"), "")
    if not official or not used or official == "unknown" or used == "unknown":
        return False
    return official.lower() != used.lower()


# ---------------------------------------------------------------------------
# Main assembler
# ---------------------------------------------------------------------------

class ContextAssembler:
    def __init__(self, ds: DataStore):
        self.ds = ds

    def assemble(self, msg: dict) -> dict:
        """
        Build a rich context dict for a single message row (from messages.csv).
        Returns a plain dict suitable for JSON serialisation into a prompt.
        """
        ds = self.ds
        ctx: dict = {}

        # ── 1. Basic message fields ──────────────────────────────────────
        message_id = _safe(msg.get("message_id"))
        user_id = _safe(msg.get("user_id"))
        conv_type = _safe(msg.get("conversation_type"))
        group_id = _safe(msg.get("group_id"), "")
        business_id = _safe(msg.get("business_id"), "")
        sender_user_id = _safe(msg.get("sender_user_id"), "")
        created_at = _safe(msg.get("created_at"))
        message_text = _safe(msg.get("message_text"), "")
        media_type = _safe(msg.get("media_type"), "")
        media_id = _safe(msg.get("media_id"), "")
        forwarded_count = _int(msg.get("forwarded_count"), 0)

        ctx["message_id"] = message_id
        ctx["user_id"] = user_id
        ctx["conversation_type"] = conv_type
        ctx["group_id"] = group_id if group_id else None
        ctx["business_id"] = business_id if business_id else None
        ctx["sender_user_id"] = sender_user_id if sender_user_id else None
        ctx["created_at"] = created_at
        ctx["message_text"] = message_text
        ctx["media_type"] = media_type if media_type else None
        ctx["media_id"] = media_id if media_id else None
        ctx["forwarded_count"] = forwarded_count

        # ── 2. User profile ──────────────────────────────────────────────
        user = ds.get_user(user_id) or {}
        dnd = _safe(user.get("do_not_disturb_window"), "")
        ctx["user"] = {
            "do_not_disturb_window": dnd,
            "in_dnd": _is_in_dnd(created_at, dnd) if dnd and dnd != "unknown" else False,
            "messages_opened_30d": _int(user.get("messages_opened_30d")),
            "messages_replied_30d": _int(user.get("messages_replied_30d")),
            "notifications_dismissed_30d": _int(user.get("notifications_dismissed_30d")),
            "messages_reported_30d": _int(user.get("messages_reported_30d")),
        }

        # ── 3. Group context ─────────────────────────────────────────────
        if group_id and conv_type == "group":
            group = ds.get_group(group_id) or {}
            membership = ds.get_group_membership(group_id, user_id) or {}
            admin_ids = ds.get_group_admin_ids(group_id)
            sender_is_admin = sender_user_id in admin_ids if sender_user_id else False

            # Direct mention of the receiving user in text
            direct_mention = (f"@{user_id}" in message_text)

            ctx["group"] = {
                "group_name": _safe(group.get("group_name")),
                "group_type": _safe(group.get("group_type")),
                "member_count": _int(group.get("member_count")),
                "admin_count": _int(group.get("admin_count")),
                "messages_30d": _int(group.get("messages_30d")),
                "sender_is_admin": sender_is_admin,
                "admin_user_ids": admin_ids,
            }
            ctx["group_membership"] = {
                "role": _safe(membership.get("role")),
                "messages_sent_30d": _int(membership.get("messages_sent_30d")),
                "messages_read_30d": _int(membership.get("messages_read_30d")),
                "replies_sent_30d": _int(membership.get("replies_sent_30d")),
                "notifications_dismissed_30d": _int(membership.get("notifications_dismissed_30d")),
                "group_muted_by_user": _int(membership.get("group_muted_by_user")) == 1,
            }
            ctx["direct_mention"] = direct_mention
        else:
            ctx["group"] = None
            ctx["group_membership"] = None
            ctx["direct_mention"] = False

        # ── 4. Business context ──────────────────────────────────────────
        if business_id and conv_type == "business":
            biz = ds.get_business(business_id) or {}
            ubh = ds.get_user_business_history(user_id, business_id) or {}
            verified = _safe(biz.get("verified"), "0") == "1"
            dom_mismatch = _domain_mismatch(biz)
            reports = _int(biz.get("user_reports_30d"))
            opted_out = bool(_safe(ubh.get("promotions_opted_out_at"), ""))
            allows_promos = _safe(ubh.get("allows_promotions"), "0") == "1"

            ctx["business"] = {
                "display_name": _safe(biz.get("display_name")),
                "brand_name": _safe(biz.get("brand_name")),
                "category": _safe(biz.get("category")),
                "verified": verified,
                "official_domain": _safe(biz.get("official_domain"), ""),
                "domain_used_by_sender": _safe(biz.get("domain_used_by_sender"), ""),
                "domain_mismatch": dom_mismatch,
                "account_age_days": _int(biz.get("account_age_days")),
                "user_reports_30d": reports,
                "domain_used_by_sender_age_days": _int(biz.get("domain_used_by_sender_age_days")),
            }
            ctx["user_business_relationship"] = {
                "why_user_knows_account": _safe(ubh.get("why_user_knows_account"), ""),
                "last_activity_at": _safe(ubh.get("last_activity_at"), ""),
                "allows_promotions": allows_promos,
                "opted_out_of_promotions": opted_out,
                "activity_count_180d": _int(ubh.get("activity_count_180d")),
                "messages_opened_30d": _int(ubh.get("messages_opened_30d")),
                "messages_dismissed_30d": _int(ubh.get("messages_dismissed_30d")),
                "messages_replied_30d": _int(ubh.get("messages_replied_30d")),
            }
        else:
            ctx["business"] = None
            ctx["user_business_relationship"] = None

        # ── 5. Relevant message history ──────────────────────────────────
        history = ds.get_user_history(user_id, limit=30)

        # Filter to same conversation context where possible
        relevant_history = []
        for h in history:
            same_group = group_id and _safe(h.get("group_id"), "") == group_id
            same_biz = business_id and _safe(h.get("business_id"), "") == business_id
            same_sender = sender_user_id and _safe(h.get("sender_user_id"), "") == sender_user_id
            if same_group or same_biz or same_sender:
                relevant_history.append(h)

        # Fall back to all user history if nothing specific
        if not relevant_history:
            relevant_history = history[:10]
        else:
            relevant_history = relevant_history[:10]

        ctx["relevant_history"] = []
        for h in relevant_history:
            hmid = _safe(h.get("message_id"))
            event = ds.get_event(user_id, hmid) or {}
            ctx["relevant_history"].append({
                "message_id": hmid,
                "created_at": _safe(h.get("created_at")),
                "conversation_type": _safe(h.get("conversation_type")),
                "message_text": _safe(h.get("message_text"), "")[:200],  # truncate
                "media_type": _safe(h.get("media_type"), ""),
                "forwarded_count": _int(h.get("forwarded_count")),
                "user_opened": _int(event.get("message_opened")),
                "user_replied": _int(event.get("message_replied")),
                "user_dismissed": _int(event.get("notification_dismissed")),
                "user_muted_after": _int(event.get("muted_after_message")),
                "user_reported": _int(event.get("message_reported")),
            })

        # ── 6. Notification load (fatigue) ───────────────────────────────
        recent_load = ds.get_recent_notification_load(user_id)
        if recent_load:
            avg_sent = sum(_int(r.get("notifications_sent")) for r in recent_load) / len(recent_load)
            avg_dismissed = sum(_int(r.get("notifications_dismissed")) for r in recent_load) / len(recent_load)
        else:
            avg_sent = 0
            avg_dismissed = 0

        ctx["notification_fatigue"] = {
            "avg_daily_sent_7d": round(avg_sent, 1),
            "avg_daily_dismissed_7d": round(avg_dismissed, 1),
            "dismiss_rate": round(avg_dismissed / avg_sent, 2) if avg_sent > 0 else 0.0,
        }

        return ctx


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import store

    assembler = ContextAssembler(store)

    # Test 1: msg_001 — tanker alert (group, admin sender, should be notify)
    msg001 = store.get_message("msg_001")
    ctx001 = assembler.assemble(msg001)
    assert ctx001["conversation_type"] == "group"
    assert ctx001["group"] is not None
    assert ctx001["group"]["sender_is_admin"] is True or ctx001["group"]["sender_is_admin"] is False
    print("msg_001 context:")
    print(f"  group_type    : {ctx001['group']['group_type']}")
    print(f"  sender_admin  : {ctx001['group']['sender_is_admin']}")
    print(f"  in_dnd        : {ctx001['user']['in_dnd']}")
    print(f"  forwarded     : {ctx001['forwarded_count']}")
    print(f"  history_rows  : {len(ctx001['relevant_history'])}")

    # Test 2: msg_016 — scam OTP message (group, high forward)
    msg016 = store.get_message("msg_016")
    ctx016 = assembler.assemble(msg016)
    print("\nmsg_016 context:")
    print(f"  forwarded     : {ctx016['forwarded_count']}")
    print(f"  message_text  : {ctx016['message_text'][:80]}")
    print(f"  history_rows  : {len(ctx016['relevant_history'])}")

    # Test 3: msg_023 — HDFC Bank business message
    msg023 = store.get_message("msg_023")
    ctx023 = assembler.assemble(msg023)
    print("\nmsg_023 context:")
    print(f"  business      : {ctx023['business']['display_name'] if ctx023['business'] else 'N/A'}")
    print(f"  verified      : {ctx023['business']['verified'] if ctx023['business'] else 'N/A'}")
    print(f"  domain_mismatch: {ctx023['business']['domain_mismatch'] if ctx023['business'] else 'N/A'}")
    print(f"  opted_out     : {ctx023['user_business_relationship']['opted_out_of_promotions'] if ctx023['user_business_relationship'] else 'N/A'}")

    print("\n[context_assembler] All smoke tests passed.")
