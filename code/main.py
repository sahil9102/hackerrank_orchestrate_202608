"""
main.py
End-to-end Message Notification Router pipeline.

Usage:
    python code/main.py [--no-llm] [--delay N] [--workers N]

Reads  : dataset/messages.csv  (and all supporting datasets)
Writes : dataset/output.csv

API key assignment (set in code/.env):
  GEMINI_API_KEY_TEXT  -> text routing  (llm_router.py)
  GEMINI_API_KEY_IMAGE -> image OCR     (media_processor.py)
  GEMINI_API_KEY_AUDIO -> voice ASR     (media_processor.py)
  GEMINI_API_KEY       -> fallback for any key not set above

Parallelism model:
  Each message is processed by a worker thread.
  Within each message, media processing (OCR / ASR) is submitted to a
  second inner thread so it runs concurrently with context assembly and
  rule filtering. By the time the LLM call starts, media text is already
  ready. This hides OCR/ASR latency behind rule-filter CPU work.

  outer pool  --- up to --workers messages in parallel
  inner future -- media processing fired immediately, joined before LLM
"""

from __future__ import annotations

import csv
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, Future, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from data_loader import store, DATASET_DIR
from context_assembler import ContextAssembler
from media_processor import MediaProcessor
from rule_filter import apply_rules
from llm_router import LLMRouter
from evidence_selector import EvidenceSelector

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------
OUTPUT_COLUMNS = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]

OUTPUT_PATH = os.path.join(DATASET_DIR, "output.csv")
CHECKPOINT_PATH = os.path.join(DATASET_DIR, "output_checkpoint.csv")

# ---------------------------------------------------------------------------
# Thread-safe checkpoint writer
# ---------------------------------------------------------------------------

_checkpoint_lock = threading.Lock()


def _load_checkpoint() -> dict[str, dict]:
    done: dict[str, dict] = {}
    if os.path.isfile(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = row.get("message_id", "").strip()
                if mid and row.get("action", "").strip():
                    done[mid] = row
        if done:
            print(f"[main] Resuming from checkpoint: {len(done)} rows already done.")
    return done


def _append_checkpoint(row: dict) -> None:
    with _checkpoint_lock:
        write_header = not os.path.isfile(CHECKPOINT_PATH)
        with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def _write_final_output(rows: list[dict], message_order: list[str]) -> None:
    row_map = {r["message_id"]: r for r in rows}
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for mid in message_order:
            if mid in row_map:
                writer.writerow(row_map[mid])


def _validate_output(rows: list[dict], expected_ids: set[str]) -> None:
    ALLOWED_ACTIONS = {"notify", "digest", "mute"}
    ALLOWED_TYPES = {
        "personal", "urgent", "event", "payment", "business_update",
        "promotion", "greeting", "forward", "spam", "scam", "unknown",
    }
    errors = []
    found_ids = set()
    for row in rows:
        mid = row.get("message_id", "")
        found_ids.add(mid)
        if row.get("action", "") not in ALLOWED_ACTIONS:
            errors.append(f"{mid}: invalid action '{row.get('action')}'")
        if row.get("message_type", "") not in ALLOWED_TYPES:
            errors.append(f"{mid}: invalid message_type '{row.get('message_type')}'")
        try:
            conf = float(row.get("confidence", 0))
            if not (0.0 <= conf <= 1.0):
                errors.append(f"{mid}: confidence {conf} out of [0,1]")
        except (TypeError, ValueError):
            errors.append(f"{mid}: non-numeric confidence")
        if not row.get("reason", "").strip():
            errors.append(f"{mid}: empty reason")

    missing = expected_ids - found_ids
    if missing:
        errors.append(f"Missing {len(missing)} IDs: {sorted(missing)[:5]}...")

    if errors:
        print("\n[validate] ERRORS found:")
        for e in errors[:10]:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print(f"[validate] Output valid: {len(rows)} rows, all checks passed.")


# ---------------------------------------------------------------------------
# Per-message processing function (runs in a worker thread)
# ---------------------------------------------------------------------------

def _process_message(
    msg: dict,
    assembler: ContextAssembler,
    media_proc: MediaProcessor,
    router: LLMRouter,
    selector: EvidenceSelector,
    use_llm: bool,
    delay_seconds: float,
    media_executor: ThreadPoolExecutor,
) -> dict:
    """
    Process one message end-to-end and return the output row dict.

    Parallelism within this function:
      1. Fire media processing as a Future immediately.
      2. Assemble context and run rule filter (CPU-bound, no API).
      3. Join the media Future — it has usually finished by now.
      4. Call LLM (or use rule fallback).
      5. Select evidence and return the row.
    """
    msg_id = str(msg.get("message_id", "")).strip()
    media_type = str(msg.get("media_type", "")).strip()
    media_id = str(msg.get("media_id", "")).strip()
    hints: dict = {}

    try:
        # -- Fire media processing immediately (runs in parallel with steps 2-3) --
        media_future: Future | None = None
        if use_llm and media_type in ("image", "voice") and media_id:
            if media_type == "image":
                fpath = store.get_image_path(media_id)
                if fpath:
                    media_future = media_executor.submit(
                        media_proc.process_image, media_id, fpath
                    )
            else:  # voice
                fpath = store.get_voice_path(media_id)
                if fpath:
                    media_future = media_executor.submit(
                        media_proc.process_voice, media_id, fpath
                    )

        # -- Step 1: Assemble context (CPU, no I/O) ----------------------------
        ctx = assembler.assemble(msg)

        # -- Step 2: Rule-based pre-filter (CPU) ------------------------------
        # We do this before joining media_future so CPU work hides media latency
        ctx["media_extracted_text"] = ""  # placeholder; filled below
        hints = apply_rules(ctx)

        # -- Step 3: Join media future (should already be done) ---------------
        if media_future is not None:
            try:
                media_result = media_future.result(timeout=120)
                media_text = media_result.get("extracted_text", "") or ""
                # Re-run rule filter only if media text adds new signal
                if media_text and not media_text.startswith("["):
                    ctx["media_extracted_text"] = media_text
                    hints = apply_rules(ctx)  # re-apply with media content
            except Exception as e:
                ctx["media_extracted_text"] = f"[MEDIA_ERROR: {e}]"

        # -- Step 4: LLM routing (or rule-only fallback) -----------------------
        if use_llm:
            routing = router.route(ctx, hints)
            # No sleep here — the per-key token bucket in llm_router.py
            # enforces the rate limit before each API call automatically.
        else:
            forced = hints.get("forced_action")
            if forced:
                routing = {
                    "action": forced,
                    "message_type": hints.get("forced_type", "unknown"),
                    "reason": hints.get("forced_reason", "Rule-based decision."),
                    "confidence": hints.get("forced_confidence", 0.80),
                    "evidence_hints": "none",
                }
            else:
                routing = _heuristic_fallback(ctx, hints.get("flags", []))

        # -- Step 5: Evidence selection ----------------------------------------
        evidence_ids = selector.select(
            msg,
            routing["action"],
            routing.get("evidence_hints", ""),
        )

        return {
            "message_id": msg_id,
            "action": routing["action"],
            "message_type": routing["message_type"],
            "reason": routing["reason"].replace("\n", " ").strip(),
            "confidence": round(float(routing["confidence"]), 3),
            "evidence_message_ids": evidence_ids,
        }

    except Exception as e:
        return {
            "message_id": msg_id,
            "action": hints.get("forced_action") or "digest",
            "message_type": hints.get("forced_type") or "unknown",
            "reason": f"Pipeline error: {str(e)[:120]}",
            "confidence": 0.5,
            "evidence_message_ids": "none",
        }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def _collect_text_keys() -> list[str]:
    """
    Collect all Gemini text-routing keys from environment variables.
    Reads GEMINI_API_KEY_TEXT, GEMINI_API_KEY_TEXT_2, GEMINI_API_KEY_TEXT_3, ...
    plus the generic GEMINI_API_KEY as a final fallback.
    Returns a deduplicated, ordered list of non-empty keys.
    """
    seen: set[str] = set()
    keys: list[str] = []

    # Primary named keys: TEXT, TEXT_2, TEXT_3, ...
    candidates = ["GEMINI_API_KEY_TEXT"] + [
        f"GEMINI_API_KEY_TEXT_{i}" for i in range(2, 10)
    ]
    # Also accept GEMINI_API_KEY_TEXT2, TEXT3 (no underscore before number)
    candidates += [f"GEMINI_API_KEY_TEXT{i}" for i in range(2, 10)]
    # Generic fallback
    candidates.append("GEMINI_API_KEY")

    for env_var in candidates:
        val = os.getenv(env_var, "").strip()
        if val and val not in seen:
            seen.add(val)
            keys.append(val)

    return keys


def run_pipeline(
    rate_limit_s: float = 4.0,
    use_llm: bool = True,
    max_workers: int = 3,
) -> None:
    """
    Process all messages and write output.csv.

    Args:
        rate_limit_s  : minimum seconds between calls to the same Gemini key.
                        Each key has its own independent token bucket, so
                        workers with different keys never block each other.
        use_llm       : False -> rule-only mode (no API calls)
        max_workers   : parallel workers. Auto-capped to the number of
                        distinct text keys so no two workers share a key.
    """
    print("=" * 65)
    print(" Message Notification Router  [parallel mode]")
    print("=" * 65)

    # Resolve text keys from environment — supports multiple keys
    text_keys  = _collect_text_keys() if use_llm else []
    image_key  = os.getenv("GEMINI_API_KEY_IMAGE", "").strip() or (text_keys[0] if text_keys else "")
    audio_key  = os.getenv("GEMINI_API_KEY_AUDIO", "").strip() or (text_keys[0] if text_keys else "")

    if not text_keys:
        print("[main] WARNING: No Gemini text key found — running in rule-only mode.")
        use_llm = False
    else:
        print(f"[main] Text keys available : {len(text_keys)}")
        for i, k in enumerate(text_keys, 1):
            print(f"  key {i}: ...{k[-4:]}")
        print(f"[main] Image key  : ...{image_key[-4:] if image_key else 'NOT SET'}")
        print(f"[main] Audio key  : ...{audio_key[-4:] if audio_key else 'NOT SET'}")
        # Cap workers to distinct text keys — no sharing, no blocking
        if max_workers > len(text_keys):
            print(f"[main] Capping workers from {max_workers} -> {len(text_keys)} (one per key)")
            max_workers = len(text_keys)
        print(f"[main] Workers    : {max_workers}")
        print(f"[main] Rate limit : {rate_limit_s}s per key  "
              f"(~{60/rate_limit_s:.0f} RPM/key, "
              f"~{max_workers * 60/rate_limit_s:.0f} RPM total)")
        from llm_router import set_rate_limit_interval
        set_rate_limit_interval(rate_limit_s)

    # One LLMRouter per text key so each worker gets its own independent bucket
    routers: list[LLMRouter] = (
        [LLMRouter(api_key=k) for k in text_keys]
        if use_llm and text_keys
        else [LLMRouter()]
    )

    assembler  = ContextAssembler(store)
    media_proc = MediaProcessor(use_api=use_llm)
    selector   = EvidenceSelector(store)

    messages = store.messages.to_dict("records")
    message_order = [str(m.get("message_id", "")).strip() for m in messages]
    expected_ids = set(message_order)

    done_rows = _load_checkpoint()
    results: list[dict] = list(done_rows.values())
    remaining = [m for m in messages if str(m.get("message_id", "")).strip() not in done_rows]

    print(f"\n[main] Total   : {len(messages)}")
    print(f"[main] Done    : {len(done_rows)}")
    print(f"[main] Pending : {len(remaining)}")
    print(f"[main] Workers : {max_workers} outer + 1 media thread per message")
    print()

    # Inner executor: handles media I/O concurrently within each message.
    # We size it at max_workers so each outer worker can fire one media job.
    media_executor = ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="media",
    )

    try:
        from tqdm import tqdm
        _tqdm = tqdm
    except ImportError:
        _tqdm = None

    completed_count = 0
    errors_count = 0

    # Outer pool: processes multiple messages in parallel
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="router",
    ) as outer_pool:
        # Submit all remaining messages, assigning each worker its own router
        future_to_msg = {
            outer_pool.submit(
                _process_message,
                msg, assembler, media_proc,
                routers[i % len(routers)],   # round-robin across key pool
                selector,
                use_llm, 0.0, media_executor,
            ): msg
            for i, msg in enumerate(remaining)
        }

        # Collect results as they complete (preserves responsiveness)
        if _tqdm:
            pbar = _tqdm(total=len(remaining), desc="Routing", unit="msg")
        else:
            pbar = None

        for future in as_completed(future_to_msg):
            row = future.result()
            results.append(row)
            _append_checkpoint(row)
            completed_count += 1
            if "Pipeline error" in row.get("reason", ""):
                errors_count += 1

            if pbar:
                pbar.update(1)
                pbar.set_postfix(errors=errors_count)
            else:
                print(f"  [{completed_count}/{len(remaining)}] {row['message_id']} -> {row['action']}")

        if pbar:
            pbar.close()

    media_executor.shutdown(wait=False)

    # Final output
    print()
    _validate_output(results, expected_ids)
    _write_final_output(results, message_order)
    print(f"[main] Written -> {OUTPUT_PATH}")

    if os.path.isfile(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("[main] Checkpoint removed.")

    # Summary
    from collections import Counter
    action_dist = Counter(r["action"] for r in results)
    type_dist   = Counter(r["message_type"] for r in results)
    avg_conf    = sum(float(r["confidence"]) for r in results) / len(results)

    print("\n-- Action distribution ------------------------------")
    for action, count in sorted(action_dist.items()):
        print(f"  {action:8s} {count:3d}  {'#' * count}")

    print("\n-- Message type distribution ------------------------")
    for mtype, count in sorted(type_dist.items(), key=lambda x: -x[1]):
        print(f"  {mtype:20s} {count:3d}")

    print(f"\n-- Average confidence : {avg_conf:.3f}")
    if errors_count:
        print(f"-- Pipeline errors    : {errors_count} (check reasons in output.csv)")
    print("\n[main] Pipeline complete.")


# ---------------------------------------------------------------------------
# Heuristic fallback (no LLM)
# ---------------------------------------------------------------------------

def _heuristic_fallback(ctx: dict, flags: list[str]) -> dict:
    """Simple signal-based routing when no API key is available."""
    group  = ctx.get("group") or {}
    mbr    = ctx.get("group_membership") or {}
    biz    = ctx.get("business") or {}
    conv   = str(ctx.get("conversation_type", ""))
    direct = ctx.get("direct_mention", False)

    if (
        direct
        or "SENDER_IS_GROUP_ADMIN" in flags
        or "VERIFIED_BUSINESS_ACTIVE_RELATIONSHIP" in flags
    ):
        if not any(f in flags for f in [
            "OTP_PRESSURE_LANGUAGE", "SUSPICIOUS_DOMAIN_IN_TEXT",
            "BUSINESS_DOMAIN_MISMATCH_SCAM", "CHAIN_FORWARD_PATTERN",
        ]):
            return {
                "action": "notify",
                "message_type": "urgent" if direct else "event",
                "reason": "Trusted sender or direct mention.",
                "confidence": 0.72,
                "evidence_hints": "sender trust and group context",
            }

    if conv == "business" and biz.get("verified"):
        return {
            "action": "digest",
            "message_type": "business_update",
            "reason": "Verified business without urgency indicators.",
            "confidence": 0.70,
            "evidence_hints": "verified business sender",
        }

    if mbr.get("group_muted_by_user") or "GROUP_MUTED_BY_USER" in flags:
        return {
            "action": "digest",
            "message_type": "personal",
            "reason": "User has muted this group.",
            "confidence": 0.70,
            "evidence_hints": "user group mute setting",
        }

    return {
        "action": "digest",
        "message_type": "unknown",
        "reason": "No strong signal; defaulting to digest.",
        "confidence": 0.60,
        "evidence_hints": "none",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import time

    # 1. Record the starting time
    start_time = time.perf_counter()

    parser = argparse.ArgumentParser(description="Message Notification Router")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Rule-only mode — no Gemini API calls",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=4.0,
        dest="rate_limit",
        help="Min seconds between calls per Gemini key (default: 4.0 = ~15 RPM free tier)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers. Set to number of distinct text keys for best throughput.",
    )
    args = parser.parse_args()

    run_pipeline(
        rate_limit_s=args.rate_limit,
        use_llm=not args.no_llm,
        max_workers=args.workers,
    )
    elapsed = time.perf_counter() - start_time
    print(f"Total time: {elapsed:.1f}s")
