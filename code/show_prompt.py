"""
show_prompt.py
Prints the exact data sent to the LLM for any message — one of each
conversation type so you can see what differs across personal/group/business.

Usage:
    python code/show_prompt.py                        # defaults: msg_001, msg_023, msg_056
    python code/show_prompt.py --ids msg_040 msg_082  # specific messages
"""

from __future__ import annotations

import argparse
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent / ".env")

from data_loader import store
from context_assembler import ContextAssembler
from rule_filter import apply_rules
from llm_router import _build_user_prompt, _build_system_prompt

assembler = ContextAssembler(store)

SEP  = "─" * 70
SEP2 = "═" * 70

def show(msg_id: str) -> None:
    msg = store.get_message(msg_id)
    if not msg:
        print(f"[show_prompt] {msg_id} not found"); return

    ctx   = assembler.assemble(msg)
    ctx["media_extracted_text"] = ""      # no live OCR for this display
    hints = apply_rules(ctx)

    user_prompt   = _build_user_prompt(ctx, hints)
    system_prompt = _build_system_prompt()

    conv = msg.get("conversation_type", "?")
    print(SEP2)
    print(f"  MESSAGE: {msg_id}  |  type: {conv}  |  text: {str(msg.get('message_text',''))[:60]!r}")
    print(SEP2)

    # ── SYSTEM PROMPT ─────────────────────────────────────────────────────
    print("\n[A] SYSTEM PROMPT  (constant for every message)")
    print(SEP)
    print(system_prompt)

    # ── USER PROMPT ───────────────────────────────────────────────────────
    print(f"\n[B] USER PROMPT  (assembled specifically for {msg_id})")
    print(SEP)
    print(user_prompt)

    # ── ANNOTATED BREAKDOWN ───────────────────────────────────────────────
    print(f"\n[C] ANNOTATED BREAKDOWN — what each line represents")
    print(SEP)

    lines = user_prompt.strip().split("\n")
    annotations = {
        "MESSAGE ID"         : "The message being evaluated",
        "Conversation type"  : "personal / group / business — determines which context blocks are populated",
        "Message text"       : "The raw text content of the message",
        "Media type"         : "image / voice / none",
        "Media extracted"    : "OCR text (image) or Groq Whisper transcript (voice note)",
        "Forwarded count"    : "How many times this message was forwarded before arriving",
        "User profile"       : "Receiving user's quiet hours, 30-day engagement stats (opened/dismissed/reported)",
        "Group"              : "Group type (society/family/work), sender admin flag, group size",
        "User group role"    : "User's role in the group, whether they muted it, per-group dismissal count",
        "DIRECT @MENTION"    : "Whether the receiving user is explicitly @mentioned in the message text",
        "Business"           : "Business name, verified status, domain mismatch flag, user reports in 30d",
        "User-business"      : "Why user knows this account, opt-out status, 30-day open/dismiss counts",
        "Notification load"  : "Average daily notifications sent to user + their dismiss rate (7-day window)",
        "Relevant history"   : "Up to 5 past messages from the same sender/group/business, with user's reaction",
        "Rule flags"         : "Signals the deterministic rule filter detected (injections, scams, opt-outs etc.)",
        "RULE PRE-DECISION"  : "When rules force a high-confidence decision — LLM MUST respect this",
    }

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        matched_key = next(
            (k for k in annotations if line_stripped.startswith(k)), None
        )
        if matched_key:
            print(f"\n  {line_stripped}")
            print(f"  {'':3s}↳  {annotations[matched_key]}")
        else:
            print(f"  {line_stripped}")   # history sub-rows etc.

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ids", nargs="+",
        default=["msg_001", "msg_023", "msg_056"],
        help="Message IDs to show (default: one per conversation type)"
    )
    args = parser.parse_args()

    for mid in args.ids:
        show(mid)
        print("\n\n")
