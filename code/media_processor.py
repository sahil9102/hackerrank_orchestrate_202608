"""
media_processor.py
Extracts text from images (OCR) and transcribes voice notes (ASR) using
separate API keys so their quotas never compete.

  Image OCR  : Gemini Flash Lite   (GEMINI_API_KEY_IMAGE → GEMINI_API_KEY)
  Voice ASR  : Groq Whisper        (GROQ_API_KEY)              ← primary
               Gemini Audio        (GEMINI_API_KEY_AUDIO → GEMINI_API_KEY) ← fallback

Groq whisper-large-v3-turbo has 20 RPM free tier and is purpose-built
for speech-to-text — much faster and more accurate than Gemini for audio.

All results are cached in memory by media_id.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "models/gemini-flash-lite-latest"

# ---------------------------------------------------------------------------
# Key resolution helpers
# ---------------------------------------------------------------------------

def _resolve_key(specific_env: str) -> str:
    """
    Return the API key for a specific modality.
    Falls back to the generic GEMINI_API_KEY if the specific one is not set.
    Raises RuntimeError if neither is set.
    """
    key = os.getenv(specific_env, "").strip()
    if key:
        return key
    fallback = os.getenv("GEMINI_API_KEY", "").strip()
    if fallback:
        return fallback
    raise RuntimeError(
        f"No API key found. Set {specific_env} or GEMINI_API_KEY in your .env file."
    )


def _make_client(api_key: str):
    """
    Return a google.generativeai GenerativeModel configured with the given key.
    Each call to this function creates an independent client — Gemini's SDK
    stores configuration globally, so we push/pop the key around each call
    instead of creating a persistent client object.
    """
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(MODEL_NAME)


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _load_image_part(path: str, api_key: str):
    """Upload image file to Gemini Files API; inline as base64 on failure."""
    import google.generativeai as genai
    ext = Path(path).suffix.lstrip(".").lower()
    mime = f"image/{ext}" if ext in ("jpg", "jpeg", "png", "gif", "webp") else "image/jpeg"
    genai.configure(api_key=api_key)
    try:
        return genai.upload_file(path, mime_type=mime)
    except Exception:
        from PIL import Image as PILImage
        import io, base64
        img = PILImage.open(path)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return {"mime_type": "image/jpeg", "data": b64}


def _ocr_via_gemini(api_key: str, path: str) -> str:
    """OCR an image using the dedicated image API key."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL_NAME)

    for attempt in range(4):
        try:
            image_part = _load_image_part(path, api_key)
            response = model.generate_content([
                image_part,
                (
                    "Extract ALL visible text from this image exactly as written. "
                    "If this is a poster, notice, or screenshot, include every word. "
                    "Return only the extracted text, nothing else."
                ),
            ])
            return response.text.strip()
        except Exception as e:
            err_str = str(e)
            is_rate = "429" in err_str or "quota" in err_str.lower()
            if attempt < 3:
                wait = (30 * (attempt + 1)) if is_rate else (2 ** attempt)
                time.sleep(wait)
            else:
                return f"[OCR_ERROR: {e}]"
    return "[OCR_ERROR: max retries]"


def _ocr_via_tesseract(path: str) -> str:
    """Fallback OCR using pytesseract (no API key required)."""
    try:
        from PIL import Image
        import pytesseract
        return pytesseract.image_to_string(Image.open(path)).strip()
    except Exception as e:
        return f"[TESSERACT_ERROR: {e}]"


# ---------------------------------------------------------------------------
# Audio helpers — Groq Whisper (primary) + Gemini Audio (fallback)
# ---------------------------------------------------------------------------

GROQ_ASR_MODEL = "whisper-large-v3-turbo"


def _transcribe_via_groq(api_key: str, path: str) -> str:
    """
    Transcribe a voice note using Groq's whisper-large-v3-turbo.
    20 RPM free tier, dedicated speech model — fastest and most accurate option.
    """
    from groq import Groq

    client = Groq(api_key=api_key)

    for attempt in range(4):
        try:
            with open(path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    model=GROQ_ASR_MODEL,
                    file=audio_file,
                    response_format="text",
                    language="en",          # hint; Whisper handles Hindi/mixed too
                )
            # Groq returns the transcript string directly in text mode
            return str(transcription).strip()
        except Exception as e:
            err_str = str(e)
            is_rate = "429" in err_str or "rate" in err_str.lower() or "quota" in err_str.lower()
            if attempt < 3:
                wait = (15 * (attempt + 1)) if is_rate else (2 ** attempt)
                print(f"\n  [media_processor] Groq rate limit, waiting {wait}s (attempt {attempt+1}/4)...")
                time.sleep(wait)
            else:
                return f"[GROQ_ASR_ERROR: {e}]"
    return "[GROQ_ASR_ERROR: max retries]"


def _load_audio_part(path: str, api_key: str):
    """Upload audio file to Gemini Files API (used as fallback)."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    return genai.upload_file(path, mime_type="audio/mpeg")


def _transcribe_via_gemini(api_key: str, path: str) -> str:
    """Fallback: transcribe via Gemini Audio if Groq key is not available."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL_NAME)

    for attempt in range(4):
        try:
            audio_part = _load_audio_part(path, api_key)
            response = model.generate_content([
                audio_part,
                (
                    "Transcribe this voice message accurately. "
                    "Return only the spoken words, no commentary."
                ),
            ])
            return response.text.strip()
        except Exception as e:
            err_str = str(e)
            is_rate = "429" in err_str or "quota" in err_str.lower()
            if attempt < 3:
                wait = (30 * (attempt + 1)) if is_rate else (2 ** attempt)
                time.sleep(wait)
            else:
                return f"[GEMINI_ASR_ERROR: {e}]"
    return "[GEMINI_ASR_ERROR: max retries]"


# ---------------------------------------------------------------------------
# Public MediaProcessor class
# ---------------------------------------------------------------------------

class MediaProcessor:
    """
    Processes images (OCR) and voice notes (ASR).

    Image OCR  : Gemini Flash Lite  (GEMINI_API_KEY_IMAGE → GEMINI_API_KEY)
    Voice ASR  : Groq Whisper       (GROQ_API_KEY)              ← primary
                 Gemini Audio       (GEMINI_API_KEY_AUDIO → GEMINI_API_KEY) ← fallback
                 Tesseract/unavailable                                       ← no-key fallback

    All results are cached in memory by media_id.
    """

    def __init__(self, use_api: bool = True):
        self._cache: dict[str, dict] = {}
        self._use_api = use_api
        self._image_key: str | None = None
        self._groq_key:  str | None = None
        self._audio_key: str | None = None  # Gemini audio fallback

        if use_api:
            try:
                self._image_key = _resolve_key("GEMINI_API_KEY_IMAGE")
            except RuntimeError:
                self._image_key = None

            # Groq is primary for audio
            self._groq_key = os.getenv("GROQ_API_KEY", "").strip() or None

            # Gemini audio is the fallback if no Groq key
            if not self._groq_key:
                try:
                    self._audio_key = _resolve_key("GEMINI_API_KEY_AUDIO")
                except RuntimeError:
                    self._audio_key = None

    # ------------------------------------------------------------------

    def process_image(self, media_id: str, file_path: str) -> dict:
        """Extract text from an image. Returns {media_id, content_type, extracted_text}."""
        if media_id in self._cache:
            return self._cache[media_id]

        if not os.path.isfile(file_path):
            result = {"media_id": media_id, "content_type": "image",
                      "extracted_text": "[FILE_NOT_FOUND]"}
            self._cache[media_id] = result
            return result

        if self._use_api and self._image_key:
            text = _ocr_via_gemini(self._image_key, file_path)
        else:
            text = _ocr_via_tesseract(file_path)

        result = {"media_id": media_id, "content_type": "image", "extracted_text": text}
        self._cache[media_id] = result
        return result

    def process_voice(self, media_id: str, file_path: str) -> dict:
        """
        Transcribe a voice note.
        Uses Groq Whisper if GROQ_API_KEY is set, otherwise falls back to
        Gemini Audio, otherwise returns unavailable marker.
        Returns {media_id, content_type, extracted_text}.
        """
        if media_id in self._cache:
            return self._cache[media_id]

        if not os.path.isfile(file_path):
            result = {"media_id": media_id, "content_type": "voice",
                      "extracted_text": "[FILE_NOT_FOUND]"}
            self._cache[media_id] = result
            return result

        if self._use_api and self._groq_key:
            text = _transcribe_via_groq(self._groq_key, file_path)
        elif self._use_api and self._audio_key:
            text = _transcribe_via_gemini(self._audio_key, file_path)
        else:
            text = "[ASR_UNAVAILABLE: set GROQ_API_KEY or GEMINI_API_KEY_AUDIO]"

        result = {"media_id": media_id, "content_type": "voice", "extracted_text": text}
        self._cache[media_id] = result
        return result

    def process(self, media_type: str, media_id: str, file_path: str) -> dict:
        """Dispatch to image or voice processor based on media_type."""
        if media_type == "image":
            return self.process_image(media_id, file_path)
        elif media_type == "voice":
            return self.process_voice(media_id, file_path)
        return {"media_id": media_id, "content_type": media_type, "extracted_text": ""}

    def get_cached(self, media_id: str) -> dict | None:
        return self._cache.get(media_id)

    def key_status(self) -> dict:
        """Return which keys are active (for diagnostics)."""
        asr_backend = (
            f"groq ({GROQ_ASR_MODEL}) ...{self._groq_key[-4:]}" if self._groq_key
            else f"gemini-audio ...{self._audio_key[-4:]}" if self._audio_key
            else "UNAVAILABLE"
        )
        return {
            "image_ocr": f"gemini-vision ...{self._image_key[-4:]}" if self._image_key else "tesseract fallback",
            "voice_asr": asr_backend,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import store

    processor = MediaProcessor(use_api=True)
    status = processor.key_status()
    print("Image OCR backend :", status["image_ocr"])
    print("Voice ASR backend :", status["voice_asr"])

    image_msgs = [m for m in store.messages.to_dict("records")
                  if str(m.get("media_type", "")).strip() == "image"]
    voice_msgs = [m for m in store.messages.to_dict("records")
                  if str(m.get("media_type", "")).strip() == "voice"]

    print(f"\nImage messages: {len(image_msgs)}, Voice messages: {len(voice_msgs)}")

    if image_msgs:
        m = image_msgs[0]
        mid = str(m.get("media_id", "")).strip()
        fpath = store.get_image_path(mid)
        print(f"\nOCR test: {mid}")
        if fpath and os.path.isfile(fpath):
            r = processor.process_image(mid, fpath)
            print(f"  Result ({len(r['extracted_text'])} chars): {r['extracted_text'][:150]!r}")

    if voice_msgs:
        m = voice_msgs[0]
        mid = str(m.get("media_id", "")).strip()
        fpath = store.get_voice_path(mid)
        print(f"\nASR test: {mid}  ({fpath})")
        if fpath and os.path.isfile(fpath):
            r = processor.process_voice(mid, fpath)
            print(f"  Result ({len(r['extracted_text'])} chars): {r['extracted_text'][:200]!r}")

    if image_msgs:
        mid = str(image_msgs[0].get("media_id", "")).strip()
        assert processor.get_cached(mid) is not None
        print("\n[media_processor] Cache test passed.")
    print("[media_processor] Smoke test complete.")
