from __future__ import annotations

import requests

from .errors import BackendError
from .openai_compat import OpenAICompatError, transcribe as compat_transcribe


def transcribe(settings, audio_bytes: bytes, content_type: str | None) -> str:
    if getattr(settings, "asr_base_url", ""):
        return _transcribe_openai_compatible(settings, audio_bytes, content_type)
    if not settings.hf_token:
        raise BackendError("HF_TOKEN is required for voice transcription.", 503, "asr_not_configured")
    try:
        response = requests.post(
            f"{settings.asr_url.rstrip('/')}/models/{settings.asr_model}",
            headers={"Authorization": f"Bearer {settings.hf_token}", "Content-Type": content_type or "audio/webm"},
            data=audio_bytes,
            timeout=120,
        )
    except requests.RequestException as error:
        raise BackendError("Could not reach Hugging Face for voice transcription.", 502, "asr_unavailable") from error
    if not response.ok:
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        raise BackendError(f"Hugging Face transcription failed ({response.status_code}): {detail}", 502, "asr_error")
    try:
        text = response.json().get("text", "").strip()
    except ValueError as error:
        raise BackendError("Hugging Face returned an invalid transcription response.", 502, "asr_error") from error
    if not text:
        raise BackendError("No speech was detected in the recording.", 422, "empty_transcription")
    return text


def _transcribe_openai_compatible(settings, audio_bytes: bytes, content_type: str | None) -> str:
    """Whisper through an OpenAI-compatible /audio/transcriptions endpoint (e.g. Groq's free tier)."""
    if not getattr(settings, "asr_api_key", ""):
        raise BackendError("ASR_API_KEY is required when ASR_BASE_URL is set.", 503, "asr_not_configured")
    try:
        text = compat_transcribe(settings.asr_base_url, settings.asr_api_key, settings.asr_model, audio_bytes, content_type)
    except OpenAICompatError as error:
        if error.status_code == 429:
            raise BackendError("Voice transcription is rate limited right now. Try again in a moment.", 429, "asr_rate_limited") from error
        raise BackendError(f"Voice transcription failed: {error}", 502, "asr_error") from error
    except requests.RequestException as error:
        raise BackendError("Could not reach the speech-to-text service.", 502, "asr_unavailable") from error
    except ValueError as error:
        raise BackendError("The speech-to-text service returned an invalid response.", 502, "asr_error") from error
    if not text:
        raise BackendError("No speech was detected in the recording.", 422, "empty_transcription")
    return text
