import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from backend import vector_store
from backend.chat_service import ChatService
from backend.config import BackendSettings
from backend.errors import BackendError
from backend.openai_compat import OpenAICompatClient, OpenAICompatError, embed, transcribe
from backend.speech_service import transcribe as speech_transcribe


class FakeAPI(BaseHTTPRequestHandler):
    """Answers like an OpenAI-compatible provider. `responses` maps a path to a list of (status, body) replies."""

    responses: dict = {}
    requests: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        FakeAPI.requests.append((self.path, self.headers.get("Authorization"), body))
        status, reply = FakeAPI.responses[self.path].pop(0)
        self.send_response(status)
        if isinstance(reply, list):  # server-sent events
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in reply:
                self.wfile.write(f"data: {event}\n\n".encode())
            return
        payload = json.dumps(reply).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def api():
    server = HTTPServer(("127.0.0.1", 0), FakeAPI)
    FakeAPI.responses, FakeAPI.requests = {}, []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def _chunk(text):
    return json.dumps({"choices": [{"delta": {"content": text}}]})


def test_chat_completion_streams_and_completes(api):
    FakeAPI.responses["/v1/chat/completions"] = [
        (200, [_chunk("Hello"), _chunk(" world"), "[DONE]"]),
        (200, {"choices": [{"message": {"content": "Full answer"}}]}),
    ]
    client = OpenAICompatClient(api, "key-1")
    streamed = client.chat_completion(model="m", messages=[{"role": "user", "content": "hi"}], stream=True)
    assert "".join(c.choices[0].delta.content for c in streamed) == "Hello world"
    complete = client.chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])
    assert complete.choices[0].message.content == "Full answer"
    assert FakeAPI.requests[0][1] == "Bearer key-1"


def test_errors_carry_status(api):
    FakeAPI.responses["/v1/chat/completions"] = [(429, {"error": {"message": "quota"}})]
    with pytest.raises(OpenAICompatError) as error:
        OpenAICompatClient(api, "k").chat_completion(model="m", messages=[])
    assert error.value.status_code == 429


def test_chat_service_falls_back_on_rate_limit(api):
    FakeAPI.responses["/v1/chat/completions"] = [
        (429, {"error": {"message": "RESOURCE_EXHAUSTED"}}),
        (200, {"choices": [{"message": {"content": "from fallback"}}]}),
    ]
    settings = BackendSettings(
        llm_base_url=api, llm_api_key="primary", chat_model="primary-model",
        llm_fallback_base_url=api, llm_fallback_api_key="backup", llm_fallback_model="backup-model",
    )
    service = ChatService(settings)
    response = service._chat_completion(None, messages=[{"role": "user", "content": "q"}], temperature=0, max_tokens=10)
    assert response.choices[0].message.content == "from fallback"
    sent = [json.loads(body)["model"] for _, _, body in FakeAPI.requests]
    assert sent == ["primary-model", "backup-model"]
    assert FakeAPI.requests[1][1] == "Bearer backup"


def test_embeddings_retry_and_normalize(api, monkeypatch):
    monkeypatch.setattr(vector_store.OpenAICompatEmbeddingFunction, "RETRY_DELAYS", (0,))
    FakeAPI.responses["/v1/embeddings"] = [
        (429, {"error": {"message": "slow down"}}),
        (200, {"data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 4.0]}]}),
    ]
    function = vector_store.OpenAICompatEmbeddingFunction("emb", "k", api)
    assert function(["a", "b"]) == [[0.6, 0.8], [0.0, 1.0]]


def test_embeddings_quota_error_is_clear(api, monkeypatch):
    monkeypatch.setattr(vector_store.OpenAICompatEmbeddingFunction, "RETRY_DELAYS", ())
    FakeAPI.responses["/v1/embeddings"] = [(429, {"error": {"message": "quota"}})]
    with pytest.raises(BackendError) as error:
        vector_store.OpenAICompatEmbeddingFunction("emb", "k", api)(["a"])
    assert error.value.status_code == 429


def test_embed_sends_dimensions(api):
    FakeAPI.responses["/v1/embeddings"] = [(200, {"data": [{"index": 0, "embedding": [1.0]}]})]
    embed(api, "k", "emb", ["a"], dimensions=768)
    assert json.loads(FakeAPI.requests[0][2])["dimensions"] == 768


def test_transcription(api):
    FakeAPI.responses["/v1/audio/transcriptions"] = [(200, {"text": " what is chapter 2 about? "})]
    settings = BackendSettings(asr_base_url=api, asr_api_key="k", asr_model="whisper-large-v3-turbo")
    assert speech_transcribe(settings, b"audio", "audio/webm;codecs=opus") == "what is chapter 2 about?"
    _, _, body = FakeAPI.requests[0]
    assert b'filename="question.webm"' in body and b"whisper-large-v3-turbo" in body


def test_transcription_requires_key():
    with pytest.raises(BackendError):
        speech_transcribe(BackendSettings(asr_base_url="http://x"), b"a", None)


def test_embeddings_honour_retry_after(monkeypatch):
    calls, waits = [], []

    def fake_embed(base_url, api_key, model, texts, dimensions=0):
        calls.append(texts)
        if len(calls) == 1:
            raise OpenAICompatError(429, "rate limit", retry_after=7)
        return [[1.0, 0.0]]

    import backend.openai_compat as compat
    monkeypatch.setattr(compat, "embed", fake_embed)
    monkeypatch.setattr(vector_store.time, "sleep", waits.append)
    assert vector_store.OpenAICompatEmbeddingFunction("emb", "k", "http://x")(["a"]) == [[1.0, 0.0]]
    assert waits == [7]
