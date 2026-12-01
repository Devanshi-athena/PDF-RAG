"""Minimal client for OpenAI-compatible APIs (Google Gemini, Groq, OpenRouter, ...).

Used when LLM_BASE_URL / EMBEDDING_BASE_URL / ASR_BASE_URL are set, so the app can run on free tiers
instead of Hugging Face Inference Providers. Only `requests` is needed. The chat client mirrors the
small part of `huggingface_hub.InferenceClient.chat_completion` that `chat_service` uses.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Iterator

import requests


class OpenAICompatError(RuntimeError):
    def __init__(self, status_code: int, message: str, retry_after: float | None = None):
        super().__init__(f"{status_code} {message}")
        self.status_code = status_code
        self.retry_after = retry_after  # seconds, from the provider's Retry-After header when it sends one


def _retry_after(response: requests.Response) -> float | None:
    try:
        value = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return value if value > 0 else None


def _raise_for_status(response: requests.Response, service: str) -> None:
    if response.ok:
        return
    try:
        body = response.json()
        if isinstance(body, list) and body:
            body = body[0]  # Gemini wraps errors in a list
        detail = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(detail, list) and detail:
            detail = detail[0].get("error", detail[0]) if isinstance(detail[0], dict) else detail[0]
        if isinstance(detail, dict):
            detail = detail.get("message") or json.dumps(detail)[:500]
    except ValueError:
        detail = response.text[:500]
    reason = {401: "Unauthorized", 402: "Payment Required", 403: "Forbidden", 429: "Too Many Requests (rate limit)"}
    raise OpenAICompatError(
        response.status_code,
        f"{reason.get(response.status_code, '')} from {service}: {detail}".strip(),
        _retry_after(response),
    )


def _url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


class OpenAICompatClient:
    """Chat completions with the same call shape and response objects that chat_service expects."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 180):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        self.timeout = timeout

    def chat_completion(self, model: str, messages, temperature: float = 0.0, max_tokens: int = 1000, stream: bool = False):
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": stream}
        response = self.session.post(
            _url(self.base_url, "chat/completions"), json=payload, stream=stream, timeout=self.timeout
        )
        _raise_for_status(response, self.base_url)
        if not stream:
            data = response.json()
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        return self._stream(response)

    @staticmethod
    def _stream(response: requests.Response) -> Iterator[SimpleNamespace]:
        response.encoding = "utf-8"
        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                choices = [
                    SimpleNamespace(delta=SimpleNamespace(content=(choice.get("delta") or {}).get("content")))
                    for choice in event.get("choices") or []
                ]
                yield SimpleNamespace(choices=choices)
        finally:
            response.close()


def embed(base_url: str, api_key: str, model: str, texts: list[str], dimensions: int = 0, timeout: int = 120) -> list[list[float]]:
    """POST /embeddings; returns one vector per input, in input order."""
    payload = {"model": model, "input": texts}
    if dimensions:
        payload["dimensions"] = dimensions
    response = requests.post(
        _url(base_url, "embeddings"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    _raise_for_status(response, base_url)
    data = response.json().get("data") or []
    data = sorted(data, key=lambda item: item.get("index", 0))
    return [item.get("embedding") for item in data]


def transcribe(base_url: str, api_key: str, model: str, audio: bytes, content_type: str | None, timeout: int = 120) -> str:
    """POST /audio/transcriptions (multipart), as served by Groq and OpenAI."""
    content_type = (content_type or "audio/webm").split(";")[0].strip()
    extension = {
        "audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/mpeg": "mp3",
        "audio/wav": "wav", "audio/x-wav": "wav", "audio/flac": "flac",
    }.get(content_type, "webm")
    response = requests.post(
        _url(base_url, "audio/transcriptions"),
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": (f"question.{extension}", audio, content_type)},
        data={"model": model, "response_format": "json"},
        timeout=timeout,
    )
    _raise_for_status(response, base_url)
    return (response.json().get("text") or "").strip()
