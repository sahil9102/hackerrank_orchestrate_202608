"""
inspect_msg.py
Dumps the complete input fed to the LLM for any sample message.
Usage: python code/inspect_msg.py sample_msg_049
"""
import sys
import csv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from data_loader import store
from context_assembler import ContextAssembler
from rule_filter import apply_rules
from llm_router import _build_system_prompt, _build_user_prompt

DATASET = Path(__file__).parent.parent / "dataset"

def inspect(msg_id: str) -> None:
    # Load from sample_messages.csv first, fall back to messages.csv
    samples = {r["message_id"].strip(): r
               for r in csv.DictReader(open(DATASET / "sample_messages.csv"))}
    msg = samples.get(msg_id) or store.get_message(msg_id)
    if not msg:
        print(f"Message {msg_id!r} not found.")
        return

    assembler = ContextAssembler(store)
    ctx = assembler.assemble(msg)
    ctx["media_extracted_text"] = ""
    hints = apply_rules(ctx)

    system_prompt = _build_system_prompt()
    user_prompt   = _build_user_prompt(ctx, hints)

    SEP  = "─" * 72
    SEP2 = "═" * 72

    # ── Raw CSV row ────────────────────────────────────────────────────
    print(SEP2)
    print(f"  RAW CSV ROW — {msg_id}")
    print(SEP2)
    for k, v in msg.items():
        print(f"  {k:<30s}: {v!r}")

    # ── Context dict (assembled signals) ──────────────────────────────
    print(f"\n{SEP2}")
    print("  ASSEMBLED CONTEXT DICT (full Python object)")
    print(SEP2)
    import json
    # Convert non-serialisable bools cleanly
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(i) for i in obj]
        return obj
    print(json.dumps(_clean(ctx), indent=2, ensure_ascii=False, default=str))

    # ── Rule filter output ─────────────────────────────────────────────
    print(f"\n{SEP2}")
    print("  RULE FILTER OUTPUT")
    print(SEP2)
    print(f"  forced_action     : {hints.get('forced_action')!r}")
    print(f"  forced_type       : {hints.get('forced_type')!r}")
    print(f"  forced_confidence : {hints.get('forced_confidence')!r}")
    print(f"  forced_reason     : {hints.get('forced_reason')!r}")
    print(f"  flags             : {hints.get('flags')}")

    llm_skipped = hints.get("forced_action") and (hints.get("forced_confidence") or 0) >= 0.87
    print(f"\n  LLM call skipped  : {llm_skipped}")
    if llm_skipped:
        print("  (Decision is taken entirely from rules — LLM not called)")

    # ── System prompt ──────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print(f"  SYSTEM PROMPT  ({len(system_prompt)} chars total)")
    print(SEP2)
    print(system_prompt)

    # ── User prompt ────────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print(f"  USER PROMPT  ({len(user_prompt)} chars total)")
    print(SEP2)
    print(user_prompt)

    # ── Full prompt sent to Gemini ─────────────────────────────────────
    full = system_prompt + "\n\n---\n\n" + user_prompt
    print(f"\n{SEP2}")
    print(f"  FULL PROMPT (system + user)  — {len(full)} chars  /  ~{len(full)//4} tokens")
    print(SEP2)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "sample_msg_049"
    inspect(target)
