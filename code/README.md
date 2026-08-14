# Message Notification Router — Solution

AI-powered WhatsApp notification router for the HackerRank Orchestrate challenge.
Classifies every incoming message as `notify`, `digest`, or `mute` using
Gemini Flash Lite, Groq Whisper, deterministic rule filters, and historical
interaction evidence.

**Achieved accuracy on 30 labeled samples:** 100% action, 90% message-type.

---

## Architecture

```
messages.csv
     |
     v
Context Assembler       <- user profile, group, business, history, events
     |
     v
Media Processor         <- OCR: Gemini Vision (images)
     |                     ASR: Groq whisper-large-v3-turbo (voice notes)
     v
Rule-Based Pre-filter   <- 16 deterministic rules: scam patterns, prompt
     |                     injection, opt-outs, chain forwards, domain
     |                     mismatch, high-reporter users
     v
   forced?  --------yes-------> skip LLM, use rule result
     |
     no
     v
LLM Router              <- Gemini Flash Lite, JSON MIME mode
     |                     Data-driven prompt: context signals ranked by
     |                     measured user behaviour (not group stereotypes)
     v
Evidence Selector       <- Scores historical message_ids by keyword overlap,
     |                     user interaction events, sender/group match
     v
output.csv
```

**Key design choices:**

- **Rules first, LLM second.** ~36% of messages (scam, injection, opted-out promos) are decided by rules alone — zero API calls, deterministic results.
- **Per-key rate-limit bucket.** Each Gemini text key has its own token bucket. Workers with different keys never queue behind each other.
- **Multi-key parallelism.** Add `GEMINI_API_KEY_TEXT_2`, `TEXT_3` etc. to scale throughput linearly — one worker per key, no shared quota.
- **Contextual signal weights, not stereotypes.** The LLM prompt ranks signals by measured user behaviour (dismiss rate, report count, reply rate) rather than group type or business category assumptions.
- **Groq for audio.** `whisper-large-v3-turbo` on Groq's free tier (20 RPM) is faster and more accurate than Gemini for voice transcription.

---

## Setup

### 1. Prerequisites

- Python 3.11+
- API keys (free tier):
  - [Google AI Studio](https://aistudio.google.com/app/apikey) — Gemini (text routing + image OCR)
  - [Groq Console](https://console.groq.com/keys) — Whisper (voice transcription)

### 2. Install dependencies

```bash
pip install -r code/requirements.txt
```

### 3. Configure API keys

Copy the example env file and fill in your keys:

```bash
cp code/.env.example code/.env
```

Edit `code/.env`:

```env
# Required — text routing (one key minimum)
GEMINI_API_KEY_TEXT=your_key_here

# Optional — add more text keys for faster parallel processing
# Each key gives one extra worker its own independent rate-limit quota
GEMINI_API_KEY_TEXT_2=your_second_key_here
GEMINI_API_KEY_TEXT_3=your_third_key_here

# Image OCR (Gemini Vision)
GEMINI_API_KEY_IMAGE=your_image_key_here

# Voice ASR — Groq whisper-large-v3-turbo (recommended)
GROQ_API_KEY=your_groq_key_here

# Fallback if specific keys above are not set
# GEMINI_API_KEY=your_fallback_key_here
```

**Tip:** Use the same key for `GEMINI_API_KEY_TEXT` and `GEMINI_API_KEY_IMAGE` if
you only have one, but keep `GROQ_API_KEY` separate — Groq has its own 20 RPM
quota and handles audio much better than Gemini.

---

## Running the pipeline

From the **repository root**:

```bash
python code/main.py
```

Reads `dataset/messages.csv`, writes predictions to `dataset/output.csv`.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--no-llm` | off | Rule-only mode — no API calls, ~70% accuracy |
| `--rate-limit N` | 4.0 | Minimum seconds between calls **per key** (~15 RPM free tier) |
| `--workers N` | 3 | Parallel workers. Auto-capped to the number of distinct text keys |

```bash
# Rule-only mode (no API key required, instant)
python code/main.py --no-llm

# Full LLM mode with 2 text keys (each running at 15 RPM independently)
python code/main.py --workers 2 --rate-limit 4

# 3 text keys = ~45 RPM total, completes 110 messages in ~8 minutes
python code/main.py --workers 3 --rate-limit 4
```

**Checkpoint / resume:** If the pipeline is interrupted, re-running automatically
resumes from `dataset/output_checkpoint.csv`. The checkpoint is deleted after a
clean finish.

---

## Evaluating quality

```bash
python code/evaluate.py --delay 4
```

Routes all 30 labeled rows in `dataset/sample_messages.csv` through the live
pipeline and compares results against ground-truth labels. Prints:

- Action accuracy % and message-type accuracy %
- 3x3 action confusion matrix
- Per-sample comparison table
- Misclassified cases with reasons
- Full `output.csv` stats

```bash
# Rule-only evaluation (instant, no API calls)
python code/evaluate.py --no-llm
```

**Current results:**

| Mode | Action accuracy | Type accuracy | Avg confidence |
|------|----------------|---------------|----------------|
| Rule-only | 70.0% | 43.3% | 0.756 |
| LLM (Gemini Flash Lite) | **100%** | **90.0%** | **0.883** |

---

## Rule filter

`code/rule_filter.py` implements 16 deterministic rules that run before the LLM.
Rules are data-driven — every threshold traces to a field in the dataset.

| Rule | Trigger | Action |
|------|---------|--------|
| 1 — Prompt injection | Text contains routing-override language | Force mute/scam (conf 0.97) |
| 2 — Suspicious domain | Known phishing domain in message text | Force mute/scam (conf 0.95) |
| 3 — Business domain mismatch | Unverified + mismatch + reports >= 20 | Force mute/scam (conf 0.93) |
| 4 — OTP pressure language | Pressure to share/send OTP or credential | Force mute/scam (conf 0.91) |
| 5 — Chain forward | Content matches chain-forward / health-misinfo pattern | Force mute/forward (conf 0.88) |
| 6 — Fake payment language | Fraudulent refund / clearance fee language | Force mute/scam (conf 0.90) |
| 7 — High forward count | forwarded_count >= 7 (non-business) | Soft flag `HIGH_FORWARD_COUNT` |
| 8 — Opted-out promotion | User opted out of this verified business | Force mute/promotion (conf 0.87) |
| 9 — Group muted | User muted the group + no @mention | Soft flags `GROUP_MUTED_BY_USER`, `LEAN_DIGEST_OR_MUTE` |
| 10 — DND window | Message arrived inside user's quiet hours | Soft flag `USER_IN_DND` |
| 11 — High dismiss rate | User dismissed >= 60% of relevant history | Soft flag `HIGH_HISTORICAL_DISMISS_RATE` |
| 12 — Prior reports (>=5) | User reported 5+ messages from this sender | Force mute/spam (conf 0.88) |
| 12 — Prior reports (2-4) | User reported 2-4 messages from this sender | Soft flag `USER_REPORTED_SIMILAR` |
| 13 — Direct mention | @user_id in group message text | Soft flag `DIRECT_MENTION_IN_GROUP` |
| 14 — Admin sender | sender_user_id is in group admin list | Soft flag `SENDER_IS_GROUP_ADMIN` |
| 15 — Verified active biz | Verified business + active relationship + not opted out | Soft flag `VERIFIED_BUSINESS_ACTIVE_RELATIONSHIP` |
| 16 — High reporter user | User reported >= 3 messages globally in 30d | Soft flag `HIGH_REPORTER_USER` |

---

## Utility scripts

```bash
# Inspect exactly what is sent to the LLM for any message
python code/inspect_msg.py msg_001
python code/inspect_msg.py sample_msg_049

# Print annotated user prompt for multiple messages
python code/show_prompt.py --ids msg_001 msg_023 msg_056

# Join all 13 dataset CSVs into one flat file for analysis
python code/build_dataset.py
# -> writes dataset/full_dataset.csv (110 rows x 65 columns)

# Run individual module smoke tests
python code/data_loader.py        # 110 messages, all indexes built
python code/context_assembler.py  # context dict for 3 sample messages
python code/media_processor.py    # OCR + ASR file discovery and caching
python code/rule_filter.py        # all 16 rules smoke-tested
python code/llm_router.py         # prompt construction (+ live call if key set)
python code/evidence_selector.py  # evidence ID retrieval
```

---

## File structure

```
code/
├── main.py               # Entry point — end-to-end parallel pipeline
├── data_loader.py        # Loads all 13 CSVs, O(1) lookup indexes
├── context_assembler.py  # Builds rich context dict per message
├── media_processor.py    # OCR (Gemini Vision) + ASR (Groq Whisper)
├── rule_filter.py        # 16 deterministic rules (pre-LLM filter)
├── llm_router.py         # Gemini Flash Lite router with per-key rate limiter
├── evidence_selector.py  # Maps LLM rationale to historical message_ids
├── evaluate.py           # Quality evaluation against 30 labeled samples
├── build_dataset.py      # Joins all dataset CSVs into one flat file
├── inspect_msg.py        # Full LLM prompt dump for any message ID
├── show_prompt.py        # Annotated prompt display
├── requirements.txt      # Pinned dependencies
├── .env.example          # API key template
└── README.md             # This file

dataset/
├── messages.csv          # 110 messages to classify (input)
├── output.csv            # Predictions (output — written by main.py)
├── sample_messages.csv   # 30 labeled examples (for evaluation)
├── full_dataset.csv      # Joined flat file (written by build_dataset.py)
└── ...                   # 12 supporting context CSV files + media/
```

---

## Output format

`dataset/output.csv` — one row per message, exact column order required:

| Column | Type | Description |
|--------|------|-------------|
| `message_id` | string | Incoming message ID |
| `action` | enum | `notify`, `digest`, or `mute` |
| `message_type` | enum | `personal`, `urgent`, `event`, `payment`, `business_update`, `promotion`, `greeting`, `forward`, `spam`, `scam`, or `unknown` |
| `reason` | string | 1-2 sentence explanation citing specific data signals |
| `confidence` | float | 0.0–1.0 |
| `evidence_message_ids` | string | Semicolon-separated historical message IDs, or `none` |

---

## Submission checklist

- [ ] Run `python code/main.py --workers 2 --rate-limit 4` to generate `output.csv`
- [ ] `output.csv` has exactly 110 rows (one per `message_id` in `messages.csv`)
- [ ] `output.csv` columns are in the exact required order
- [ ] Run `python code/evaluate.py --delay 4` and confirm action accuracy >= 90%
- [ ] `code/` directory included in submission zip
- [ ] No API keys or secrets committed to the repo (`.env` is git-ignored)
- [ ] Chat transcript log ready at `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt`
