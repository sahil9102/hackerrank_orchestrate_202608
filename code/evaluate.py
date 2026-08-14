"""
evaluate.py
Measures routing quality by comparing output.csv against the labeled
rows in dataset/sample_messages.csv.

Usage:
    python code/evaluate.py

Reports:
  - Per-sample comparison (expected vs actual)
  - Action accuracy %
  - Message-type accuracy %
  - Confidence calibration (mean confidence for correct vs wrong decisions)
  - Cases where evidence_message_ids appear to be relevant
  - Actionable diagnosis: which categories are misclassified most
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict, Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
DATASET_DIR = _HERE.parent / "dataset"
SAMPLE_PATH = DATASET_DIR / "sample_messages.csv"
OUTPUT_PATH = DATASET_DIR / "output.csv"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        print(f"[evaluate] File not found: {path}")
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {k.strip(): v.strip() for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _route_samples_inline(samples: list[dict], delay: float = 4.0, use_llm: bool | None = None) -> dict[str, dict]:
    """
    Route sample_messages using the same pipeline as main.py and
    return a message_id → prediction dict.

    Args:
        samples  : labeled rows from sample_messages.csv
        delay    : seconds between LLM calls
        use_llm  : override LLM flag; None = auto-detect from env
    """
    import os, time

    # Re-use the already-loaded singleton store to avoid re-reading all CSVs
    from data_loader import store as ds
    from context_assembler import ContextAssembler
    from media_processor import MediaProcessor
    from rule_filter import apply_rules
    from evidence_selector import EvidenceSelector
    from llm_router import LLMRouter
    # Import heuristic fallback once here, not inside the per-message loop
    from main import _heuristic_fallback

    assembler = ContextAssembler(ds)
    selector  = EvidenceSelector(ds)

    # Honour all three key names, same as main.py
    if use_llm is None:
        use_llm = bool(
            os.getenv("GEMINI_API_KEY_TEXT", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
    router     = LLMRouter() if use_llm else None
    media_proc = MediaProcessor(use_api=use_llm)

    # Set the token bucket interval so evaluate respects the same rate limit
    if use_llm:
        from llm_router import set_rate_limit_interval
        set_rate_limit_interval(delay)

    predictions: dict[str, dict] = {}
    for s in samples:
        mid        = s.get("message_id", "").strip()
        media_type = str(s.get("media_type", "")).strip()
        media_id   = str(s.get("media_id", "")).strip()
        try:
            ctx = assembler.assemble(s)

            # ── Media processing (same as main.py) ───────────────────────
            media_text = ""
            if use_llm and media_type == "image" and media_id:
                fpath = ds.get_image_path(media_id)
                if fpath:
                    media_text = media_proc.process_image(media_id, fpath).get("extracted_text", "")
            elif use_llm and media_type == "voice" and media_id:
                fpath = ds.get_voice_path(media_id)
                if fpath:
                    media_text = media_proc.process_voice(media_id, fpath).get("extracted_text", "")
            ctx["media_extracted_text"] = media_text

            hints = apply_rules(ctx)

            if router and use_llm:
                routing = router.route(ctx, hints)
                # No explicit sleep — token bucket in llm_router handles pacing
            else:
                forced = hints.get("forced_action")
                if forced:
                    routing = {
                        "action": forced,
                        "message_type": hints.get("forced_type", "unknown"),
                        "reason": hints.get("forced_reason", "Rule decision."),
                        "confidence": hints.get("forced_confidence", 0.80),
                        "evidence_hints": "none",
                    }
                else:
                    routing = _heuristic_fallback(ctx, hints.get("flags", []))

            evidence_ids = selector.select(s, routing["action"], routing.get("evidence_hints", ""))
            predictions[mid] = {
                "message_id": mid,
                "action": routing["action"],
                "message_type": routing["message_type"],
                "reason": routing["reason"],
                "confidence": round(float(routing["confidence"]), 3),
                "evidence_message_ids": evidence_ids,
            }
        except Exception as e:
            predictions[mid] = {
                "message_id": mid,
                "action": "digest",
                "message_type": "unknown",
                "reason": f"eval error: {e}",
                "confidence": 0.5,
                "evidence_message_ids": "none",
            }
    return predictions


def evaluate(verbose: bool = True, delay: float = 4.0, use_llm: bool | None = None) -> dict:
    """
    Compare pipeline predictions against sample_messages.csv ground truth.
    Routes all sample messages through the pipeline inline, then compares.

    Args:
        verbose : print per-sample comparison table
        delay   : seconds between LLM calls (default 4.0 for free tier)
        use_llm : True/False to force LLM on/off; None = auto-detect from env
    """
    samples = _load_csv(SAMPLE_PATH)
    outputs = _load_csv(OUTPUT_PATH)

    if not samples:
        print("[evaluate] No sample data found — cannot evaluate.")
        return {}

    # Extract only rows that have ground-truth labels (action column filled)
    labeled = [
        s for s in samples
        if s.get("action", "").strip() in {"notify", "digest", "mute"}
    ]

    if not labeled:
        print("[evaluate] No labeled rows found in sample_messages.csv.")
        return {}

    print(f"[evaluate] Routing {len(labeled)} sample messages through the pipeline...")
    print(f"[evaluate] LLM delay: {delay}s between calls")
    output_map: dict[str, dict] = _route_samples_inline(labeled, delay=delay, use_llm=use_llm)
    print(f"[evaluate] Done. output.csv has {len(outputs)} rows (main dataset).")
    print()

    print(f"[evaluate] Comparing against {len(labeled)} labeled sample rows.")

    # ── Per-sample comparison ──────────────────────────────────────────────
    action_results: list[bool] = []
    type_results: list[bool] = []
    conf_correct: list[float] = []
    conf_wrong: list[float] = []

    # Track misclassification patterns
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    type_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    missed_cases: list[dict] = []

    COLS = f"{'ID':18s} {'EXPECT_ACT':12s} {'GOT_ACT':10s} {'EXPECT_TYPE':20s} {'GOT_TYPE':20s} {'CONF':6s} {'OK?':4s}"
    if verbose:
        print(COLS)
        print("-" * len(COLS))

    for s in labeled:
        mid = s["message_id"]
        expected_action = s["action"].strip().lower()
        expected_type = s["message_type"].strip().lower()
        expected_conf_raw = s.get("confidence", "").strip()

        pred = output_map.get(mid)

        if pred is None:
            if verbose:
                print(f"  {mid:18s} NOT FOUND IN OUTPUT")
            action_results.append(False)
            type_results.append(False)
            missed_cases.append({"message_id": mid, "reason": "not in output"})
            continue

        got_action = pred["action"].strip().lower()
        got_type = pred["message_type"].strip().lower()
        try:
            got_conf = float(pred["confidence"])
        except (TypeError, ValueError):
            got_conf = 0.0

        action_ok = got_action == expected_action
        type_ok = got_type == expected_type

        action_results.append(action_ok)
        type_results.append(type_ok)

        confusion[expected_action][got_action] += 1
        type_confusion[expected_type][got_type] += 1

        if action_ok:
            conf_correct.append(got_conf)
        else:
            conf_wrong.append(got_conf)
            missed_cases.append({
                "message_id": mid,
                "expected_action": expected_action,
                "got_action": got_action,
                "expected_type": expected_type,
                "got_type": got_type,
                "confidence": got_conf,
                "reason": pred.get("reason", "")[:80],
            })

        action_mark = "✓" if action_ok else "✗"
        type_mark = "✓" if type_ok else "~"

        if verbose:
            print(
                f"  {mid:18s} {expected_action:12s} {got_action:10s} "
                f"{expected_type:20s} {got_type:20s} "
                f"{got_conf:5.2f}  {action_mark}{type_mark}"
            )

    # ── Summary metrics ────────────────────────────────────────────────────
    n = len(labeled)
    action_acc = sum(action_results) / n if n > 0 else 0.0
    type_acc = sum(type_results) / n if n > 0 else 0.0
    mean_conf_correct = sum(conf_correct) / len(conf_correct) if conf_correct else 0.0
    mean_conf_wrong = sum(conf_wrong) / len(conf_wrong) if conf_wrong else 0.0

    print()
    print("=" * 55)
    print(" EVALUATION SUMMARY")
    print("=" * 55)
    print(f"  Labeled samples evaluated : {n}")
    print(f"  Action accuracy           : {action_acc*100:.1f}%  ({sum(action_results)}/{n})")
    print(f"  Message-type accuracy     : {type_acc*100:.1f}%  ({sum(type_results)}/{n})")
    print(f"  Mean confidence (correct) : {mean_conf_correct:.3f}")
    print(f"  Mean confidence (wrong)   : {mean_conf_wrong:.3f}")
    print()

    # ── Confusion matrix ───────────────────────────────────────────────────
    print("  Action confusion matrix (rows=expected, cols=predicted):")
    all_actions = ["notify", "digest", "mute"]
    header = f"  {'':10s}" + "".join(f"{a:10s}" for a in all_actions)
    print(header)
    for exp in all_actions:
        row_vals = "".join(f"{confusion[exp].get(got, 0):10d}" for got in all_actions)
        print(f"  {exp:10s}{row_vals}")
    print()

    # ── Misclassified cases ────────────────────────────────────────────────
    if missed_cases:
        print(f"  Misclassified / missing ({len(missed_cases)} cases):")
        for mc in missed_cases:
            mid = mc.get("message_id", "?")
            exp = mc.get("expected_action", "?")
            got = mc.get("got_action", "?")
            reason = mc.get("reason", "")[:60]
            print(f"    {mid:18s}  expected={exp:8s}  got={got:8s}  reason={reason!r}")
        print()

    # ── Diagnosis ─────────────────────────────────────────────────────────
    print("  Diagnosis:")
    if action_acc >= 0.90:
        print("  ✓ Action accuracy >= 90% — excellent baseline.")
    elif action_acc >= 0.80:
        print("  ✓ Action accuracy >= 80% — good baseline.")
        print("  → Consider tuning LLM prompt for remaining misclassifications.")
    elif action_acc >= 0.65:
        print("  ⚠ Action accuracy 65-80% — needs improvement.")
        print("  → Review rule_filter thresholds and LLM few-shot examples.")
    else:
        print("  ✗ Action accuracy < 65% — significant issues.")
        print("  → Ensure OPENAI_API_KEY is set and main.py was run with LLM enabled.")

    # Most common misclassification direction
    for exp in all_actions:
        for got in all_actions:
            if exp != got and confusion[exp][got] >= 2:
                print(f"  → Frequent: expected={exp} → got={got} ({confusion[exp][got]} times)")

    print()
    print("=" * 55)

    return {
        "n": n,
        "action_accuracy": action_acc,
        "type_accuracy": type_acc,
        "mean_conf_correct": mean_conf_correct,
        "mean_conf_wrong": mean_conf_wrong,
        "missed_cases": missed_cases,
    }


# ---------------------------------------------------------------------------
# Additional checks on the full output
# ---------------------------------------------------------------------------

def check_full_output() -> None:
    """Print sanity stats on the complete output.csv."""
    outputs = _load_csv(OUTPUT_PATH)
    if not outputs:
        return

    n = len(outputs)
    action_dist = Counter(r["action"] for r in outputs)
    type_dist = Counter(r["message_type"] for r in outputs)
    no_evidence = sum(1 for r in outputs if r.get("evidence_message_ids", "").strip() == "none")
    empty_reason = sum(1 for r in outputs if not r.get("reason", "").strip())

    try:
        avg_conf = sum(float(r["confidence"]) for r in outputs) / n
    except (ValueError, ZeroDivisionError):
        avg_conf = 0.0

    print("\n── Full output.csv stats ─────────────────────────────")
    print(f"  Total rows        : {n}")
    print(f"  Action dist       : {dict(action_dist)}")
    print(f"  Avg confidence    : {avg_conf:.3f}")
    print(f"  No evidence (none): {no_evidence}/{n}")
    print(f"  Empty reasons     : {empty_reason}/{n}")

    # Check message types
    unknown_count = type_dist.get("unknown", 0)
    if unknown_count > n * 0.3:
        print(f"  ⚠ High 'unknown' type count: {unknown_count}/{n} "
              f"— enable LLM for better type classification.")
    else:
        print(f"  ✓ Type distribution looks reasonable.")

    print(f"  Top types: {type_dist.most_common(5)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")

    parser = argparse.ArgumentParser(description="Evaluate routing quality against sample labels")
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="Seconds between LLM calls (default: 4.0 for free tier)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Rule-only mode — skip all LLM calls",
    )
    args = parser.parse_args()

    use_llm_flag = False if args.no_llm else None  # None = auto-detect

    result = evaluate(verbose=True, delay=args.delay, use_llm=use_llm_flag)
    check_full_output()

    if result and result.get("action_accuracy", 0) < 0.50:
        print("\n[evaluate] Action accuracy below 50% — check pipeline configuration.")
        sys.exit(1)
