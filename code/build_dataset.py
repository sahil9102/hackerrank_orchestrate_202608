"""
build_dataset.py
Joins all 13 dataset CSV files into a single wide DataFrame where every
row is one incoming message fully enriched with every available signal.

Output columns (in order):
  ── Core message ──────────────────────────────────────────────────────
  message_id, user_id, conversation_type, created_at
  message_text, media_type, media_id, forwarded_count

  ── Receiving user ────────────────────────────────────────────────────
  user_dnd_window, user_in_dnd (computed)
  user_opened_30d, user_replied_30d
  user_dismissed_30d, user_reported_30d
  user_avg_notif_sent_7d, user_avg_notif_dismissed_7d, user_dismiss_rate

  ── Group (null for non-group messages) ───────────────────────────────
  group_id, group_name, group_type, group_member_count, group_admin_count
  group_messages_30d, sender_is_admin
  member_role, member_muted_group, member_sent_30d, member_read_30d
  member_replies_30d, member_dismissed_30d, direct_mention

  ── Business (null for non-business messages) ─────────────────────────
  business_id, business_name, business_category, business_verified
  business_official_domain, business_sender_domain, business_domain_mismatch
  business_account_age_days, business_user_reports_30d
  biz_why_known, biz_allows_promos, biz_opted_out
  biz_activity_180d, biz_opened_30d, biz_dismissed_30d, biz_replied_30d

  ── Media paths ───────────────────────────────────────────────────────
  media_file_path

  ── Routing output ────────────────────────────────────────────────────
  action, message_type, reason, confidence, evidence_message_ids

Usage:
    python code/build_dataset.py                  # prints summary + saves CSV
    python code/build_dataset.py --output flat.csv
    python code/build_dataset.py --no-save        # prints only, no file written
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, time
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE    = Path(__file__).parent
DATASET  = _HERE.parent / "dataset"
DEFAULT_OUT = DATASET / "full_dataset.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATASET / name, dtype=str).apply(
        lambda c: c.str.strip() if c.dtype == "object" else c
    )


def _in_dnd(created_at: str, dnd_window: str) -> bool:
    """Return True if message arrives inside the user's DND window."""
    try:
        msg_t = datetime.strptime(created_at, "%Y-%m-%d %H:%M").time()
        start_s, end_s = dnd_window.split("-")
        start = time.fromisoformat(start_s.strip())
        end   = time.fromisoformat(end_s.strip())
        if start <= end:
            return start <= msg_t <= end
        return msg_t >= start or msg_t <= end   # midnight-crossing window
    except Exception:
        return False


def _safe(val) -> str:
    s = str(val).strip() if pd.notna(val) else ""
    return "" if s.lower() in ("nan", "none") else s


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build() -> pd.DataFrame:

    # ── Load all raw tables ───────────────────────────────────────────────
    messages         = _read("sample_messages.csv")
    users            = _read("users.csv")
    groups           = _read("groups.csv")
    group_members    = _read("group_members.csv")
    businesses       = _read("business_accounts.csv")
    user_biz_hist    = _read("user_business_history.csv")
    msg_history      = _read("message_history.csv")
    msg_events       = _read("message_events.csv")
    images           = _read("images.csv")
    voice_notes      = _read("voice_notes.csv")
    notif_summary    = _read("daily_notification_summary.csv")
    output           = _read("output.csv")

    # ── Rename columns to avoid collisions before merging ─────────────────

    users = users.rename(columns={
        "do_not_disturb_window":      "user_dnd_window",
        "messages_opened_30d":        "user_opened_30d",
        "messages_replied_30d":       "user_replied_30d",
        "notifications_dismissed_30d":"user_dismissed_30d",
        "messages_reported_30d":      "user_reported_30d",
    })

    groups = groups.rename(columns={
        "group_name":     "group_name",
        "group_type":     "group_type",
        "member_count":   "group_member_count",
        "admin_count":    "group_admin_count",
        "messages_30d":   "group_messages_30d",
        "created_at":     "group_created_at",
    })

    group_members = group_members.rename(columns={
        "role":                        "member_role",
        "joined_at":                   "member_joined_at",
        "messages_sent_30d":           "member_sent_30d",
        "messages_read_30d":           "member_read_30d",
        "replies_sent_30d":            "member_replies_30d",
        "notifications_dismissed_30d": "member_dismissed_30d",
        "group_muted_by_user":         "member_muted_group",
    })

    businesses = businesses.rename(columns={
        "display_name":                "business_name",
        "category":                    "business_category",
        "verified":                    "business_verified",
        "official_domain":             "business_official_domain",
        "domain_used_by_sender":       "business_sender_domain",
        "account_age_days":            "business_account_age_days",
        "messages_sent_30d":           "business_messages_sent_30d",
        "user_reports_30d":            "business_user_reports_30d",
        "domain_used_by_sender_age_days": "business_sender_domain_age_days",
    })

    user_biz_hist = user_biz_hist.rename(columns={
        "why_user_knows_account":  "biz_why_known",
        "last_activity_at":        "biz_last_activity_at",
        "allows_promotions":       "biz_allows_promos",
        "promotions_opted_out_at": "biz_opted_out_at",
        "activity_count_180d":     "biz_activity_180d",
        "messages_opened_30d":     "biz_opened_30d",
        "messages_dismissed_30d":  "biz_dismissed_30d",
        "messages_replied_30d":    "biz_replied_30d",
        "last_reply_at":           "biz_last_reply_at",
    })

    output = output.rename(columns={
        "action":               "action",
        "message_type":         "message_type",
        "reason":               "reason",
        "confidence":           "confidence",
        "evidence_message_ids": "evidence_message_ids",
    })

    # ── Step 1: Start from messages ───────────────────────────────────────
    df = messages.copy()

    # ── Step 2: Join receiving-user profile ───────────────────────────────
    df = df.merge(users, on="user_id", how="left")

    # Compute in_dnd per row
    df["user_in_dnd"] = df.apply(
        lambda r: _in_dnd(_safe(r["created_at"]), _safe(r["user_dnd_window"])),
        axis=1,
    )

    # ── Step 3: Join notification fatigue (7-day average per user) ────────
    notif_summary["notifications_sent"]      = pd.to_numeric(notif_summary["notifications_sent"],      errors="coerce")
    notif_summary["notifications_dismissed"] = pd.to_numeric(notif_summary["notifications_dismissed"], errors="coerce")

    notif_agg = (
        notif_summary
        .groupby("user_id", as_index=False)
        .agg(
            user_avg_notif_sent_7d      =("notifications_sent",      "mean"),
            user_avg_notif_dismissed_7d =("notifications_dismissed",  "mean"),
        )
    )
    notif_agg["user_dismiss_rate"] = (
        notif_agg["user_avg_notif_dismissed_7d"]
        / notif_agg["user_avg_notif_sent_7d"].replace(0, float("nan"))
    ).round(3)
    notif_agg["user_avg_notif_sent_7d"]      = notif_agg["user_avg_notif_sent_7d"].round(1)
    notif_agg["user_avg_notif_dismissed_7d"] = notif_agg["user_avg_notif_dismissed_7d"].round(1)

    df = df.merge(notif_agg, on="user_id", how="left")

    # ── Step 4: Join group info (only for group messages) ─────────────────
    df = df.merge(
        groups[["group_id","group_name","group_type",
                "group_member_count","group_admin_count","group_messages_30d"]],
        on="group_id", how="left",
    )

    # Identify group admins so we can set sender_is_admin
    admins = (
        group_members[group_members["member_role"] == "admin"]
        [["group_id","user_id"]]
        .rename(columns={"user_id": "admin_user_id"})
    )
    # Build a set of (group_id, user_id) admin pairs for fast lookup
    admin_pairs = set(zip(admins["group_id"], admins["admin_user_id"]))
    df["sender_is_admin"] = df.apply(
        lambda r: (
            True
            if (_safe(r["group_id"]), _safe(r["sender_user_id"])) in admin_pairs
            else (False if _safe(r["group_id"]) else None)
        ),
        axis=1,
    )

    # Join the receiving user's membership info in this group
    membership = group_members[["group_id","user_id",
                                "member_role","member_muted_group",
                                "member_sent_30d","member_read_30d",
                                "member_replies_30d","member_dismissed_30d"]]
    df = df.merge(membership, on=["group_id","user_id"], how="left")

    # Direct mention: does the message text contain @{user_id}?
    df["direct_mention"] = df.apply(
        lambda r: (
            f"@{r['user_id']}" in _safe(r["message_text"])
            if _safe(r["group_id"]) else None
        ),
        axis=1,
    )

    # ── Step 5: Join business info (only for business messages) ───────────
    df = df.merge(
        businesses[["business_id","business_name","brand_name",
                    "business_category","business_verified",
                    "business_official_domain","business_sender_domain",
                    "business_account_age_days","business_user_reports_30d",
                    "business_sender_domain_age_days"]],
        on="business_id", how="left",
    )

    # Domain mismatch flag
    df["business_domain_mismatch"] = df.apply(
        lambda r: (
            _safe(r["business_official_domain"]).lower()
            != _safe(r["business_sender_domain"]).lower()
            if _safe(r["business_id"]) and _safe(r["business_official_domain"])
            else None
        ),
        axis=1,
    )

    # Join user-business relationship
    df = df.merge(
        user_biz_hist[["user_id","business_id",
                       "biz_why_known","biz_allows_promos","biz_opted_out_at",
                       "biz_activity_180d","biz_opened_30d",
                       "biz_dismissed_30d","biz_replied_30d"]],
        on=["user_id","business_id"], how="left",
    )
    # Simplify opted_out to boolean
    df["biz_opted_out"] = df["biz_opted_out_at"].apply(
        lambda v: True if _safe(v) else False
    )

    # ── Step 6: Join media file paths ─────────────────────────────────────
    images_map     = dict(zip(images["image_id"],      images["file_path"]))
    voice_map      = dict(zip(voice_notes["voice_note_id"], voice_notes["file_path"]))

    def _media_path(row):
        mt  = _safe(row.get("media_type"))
        mid = _safe(row.get("media_id"))
        if not mid:
            return None
        if mt == "image":
            return str(DATASET / images_map[mid]) if mid in images_map else None
        if mt == "voice":
            return str(DATASET / voice_map[mid])  if mid in voice_map  else None
        return None

    df["media_file_path"] = df.apply(_media_path, axis=1)

    # ── Step 7: Aggregate historical message stats per (user_id) ──────────
    msg_events_num = msg_events.copy()
    for col in ["message_opened","message_replied","notification_dismissed",
                "muted_after_message","message_reported"]:
        msg_events_num[col] = pd.to_numeric(msg_events_num[col], errors="coerce")

    events_agg = (
        msg_events_num
        .groupby("user_id", as_index=False)
        .agg(
            hist_total_messages    =("message_id",             "count"),
            hist_open_count        =("message_opened",         "sum"),
            hist_reply_count       =("message_replied",        "sum"),
            hist_dismiss_count     =("notification_dismissed", "sum"),
            hist_muted_count       =("muted_after_message",    "sum"),
            hist_reported_count    =("message_reported",       "sum"),
        )
    )
    events_agg["hist_open_rate"]    = (events_agg["hist_open_count"]    / events_agg["hist_total_messages"]).round(2)
    events_agg["hist_dismiss_rate"] = (events_agg["hist_dismiss_count"] / events_agg["hist_total_messages"]).round(2)
    events_agg["hist_report_rate"]  = (events_agg["hist_reported_count"]/ events_agg["hist_total_messages"]).round(2)

    df = df.merge(events_agg, on="user_id", how="left")

    # ── Step 8: Join routing output ───────────────────────────────────────
    df = df.merge(output, on="message_id", how="left")

    # ── Step 9: Clean up and reorder columns ──────────────────────────────
    ordered = [
        # Core message
        "message_id", "user_id", "conversation_type", "created_at",
        "message_text", "media_type", "media_id", "media_file_path", "forwarded_count",

        # Receiving user
        "user_dnd_window", "user_in_dnd",
        "user_opened_30d", "user_replied_30d",
        "user_dismissed_30d", "user_reported_30d",
        "user_avg_notif_sent_7d", "user_avg_notif_dismissed_7d", "user_dismiss_rate",

        # Historical engagement
        "hist_total_messages", "hist_open_count", "hist_open_rate",
        "hist_reply_count", "hist_dismiss_count", "hist_dismiss_rate",
        "hist_muted_count", "hist_reported_count", "hist_report_rate",

        # Group
        "group_id", "group_name", "group_type",
        "group_member_count", "group_admin_count", "group_messages_30d",
        "sender_is_admin",
        "member_role", "member_muted_group",
        "member_sent_30d", "member_read_30d",
        "member_replies_30d", "member_dismissed_30d",
        "direct_mention",

        # Business
        "business_id", "business_name", "brand_name", "business_category",
        "business_verified", "business_official_domain", "business_sender_domain",
        "business_domain_mismatch", "business_account_age_days",
        "business_user_reports_30d", "business_sender_domain_age_days",
        "biz_why_known", "biz_allows_promos",
        "biz_opted_out_at", "biz_opted_out",
        "biz_activity_180d", "biz_opened_30d", "biz_dismissed_30d", "biz_replied_30d",

        # Routing output
        "action", "message_type", "reason", "confidence", "evidence_message_ids",
    ]
    # Keep only columns that actually exist (graceful if output.csv is missing)
    ordered = [c for c in ordered if c in df.columns]
    df = df[ordered]

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Join all dataset CSVs into one flat file")
    parser.add_argument("--output",  default=str(DEFAULT_OUT), help="Output CSV path")
    parser.add_argument("--no-save", action="store_true",      help="Print summary only, don't write file")
    args = parser.parse_args()

    print("Building joined dataset...")
    df = build()

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Rows             : {len(df)}")
    print(f"  Columns          : {len(df.columns)}")
    print(f"  Conversation types: {df['conversation_type'].value_counts().to_dict()}")
    if "action" in df.columns:
        print(f"  Action dist      : {df['action'].value_counts().to_dict()}")
    print(f"  Media messages   : {df['media_type'].notna().sum()} "
          f"(image={( df['media_type']=='image').sum()}, "
          f"voice={(df['media_type']=='voice').sum()})")
    print(f"  Null group_id    : {df['group_id'].isna().sum()} (personal/business rows)")
    print(f"  Null business_id : {df['business_id'].isna().sum()} (personal/group rows)")
    print(f"\n  Columns:")
    for i, col in enumerate(df.columns, 1):
        null_count = df[col].isna().sum()
        print(f"    {i:2d}. {col:<40s} nulls={null_count}")

    # ── Sample rows ───────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Sample rows (one per conversation type):\n")
    for conv_type in ["personal", "group", "business"]:
        subset = df[df["conversation_type"] == conv_type]
        if not subset.empty:
            row = subset.iloc[0]
            print(f"  [{conv_type.upper()}]  {row['message_id']}")
            print(f"    text       : {str(row['message_text'])[:80]!r}")
            if conv_type == "group":
                print(f"    group      : {row.get('group_name')}  ({row.get('group_type')})")
                print(f"    sender_admin: {row.get('sender_is_admin')}")
            if conv_type == "business":
                print(f"    business   : {row.get('business_name')}  verified={row.get('business_verified')}")
                print(f"    domain_mismatch: {row.get('business_domain_mismatch')}")
            if "action" in df.columns:
                print(f"    action     : {row.get('action')} / {row.get('message_type')}")
            print()

    # ── Save ──────────────────────────────────────────────────────────────
    if not args.no_save:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}  ({out_path.stat().st_size // 1024} KB)")
    else:
        print("  (--no-save: file not written)")
