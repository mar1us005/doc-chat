"""The transcription endpoint with a stand-in transcriber; the real Whisper model runs in tests/test_real_voice.py."""
from fastapi.testclient import TestClient

from doc_chat.app import create_app
from doc_chat.speech import MAX_AUDIO_BYTES, SpeechUnavailable, Transcriber
from doc_chat.store import Library


class FakeTranscriber:
    def transcribe(self, audio):
        if not audio:
            raise ValueError("Înregistrarea e goală.")
        return "Câte zile de concediu am?"


class MissingTranscriber:
    def transcribe(self, audio):
        raise SpeechUnavailable('Recunoașterea vocii cere: pip install -e ".[voice]"')


def test_transcribe_endpoint(tmp_path):
    client = TestClient(create_app(Library(tmp_path), transcriber=FakeTranscriber()))
    assert client.get("/api/status").json()["voice"] is True
    reply = client.post("/api/transcribe", files={"audio": ("q.webm", b"fake-audio", "audio/webm")})
    assert reply.json() == {"text": "Câte zile de concediu am?"}
    assert client.post("/api/transcribe", files={"audio": ("q.webm", b"", "audio/webm")}).status_code == 422


def test_missing_voice_package_is_reported(tmp_path):
    client = TestClient(create_app(Library(tmp_path), transcriber=MissingTranscriber()))
    reply = client.post("/api/transcribe", files={"audio": ("q.webm", b"x", "audio/webm")})
    assert reply.status_code == 501 and "voice" in reply.json()["detail"]


def test_audio_size_limit():
    transcriber = Transcriber()
    for audio, message in ((b"", "goală"), (b"x" * (MAX_AUDIO_BYTES + 1), "10 MB")):
        try:
            transcriber.transcribe(audio)
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError("expected ValueError")


class FakeSpeaker:
    def speak(self, text):
        return b"RIFF" + text.encode()


def test_speak_endpoint(tmp_path):
    client = TestClient(create_app(Library(tmp_path), speaker=FakeSpeaker()))
    assert client.get("/api/status").json()["speak"] is True
    reply = client.post("/api/speak", json={"text": "Ai 28 de zile."})
    assert reply.headers["content-type"] == "audio/wav" and reply.content == b"RIFFAi 28 de zile."
    assert client.post("/api/speak", json={"text": ""}).status_code == 422
