"""Speech to text, run locally with faster-whisper (Whisper on CTranslate2), so recordings never leave the server.

The model (default `small`, multilingual) is downloaded once into DOC_CHAT_MODELS. Audio in any format that FFmpeg
reads (webm/opus from the browser, wav, mp3, ogg) is accepted. Needs the `voice` extra: pip install -e ".[voice]"
"""
from __future__ import annotations

import os
import tempfile
import threading

MAX_AUDIO_BYTES = 10 * 1024 * 1024


class SpeechUnavailable(RuntimeError):
    pass


class Transcriber:
    def __init__(self, model: str | None = None, language: str | None = None):
        self.model_name = model or os.environ.get("DOC_CHAT_WHISPER_MODEL", "small")
        self.language = language or os.environ.get("DOC_CHAT_LANGUAGE", "ro")
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as error:
                    raise SpeechUnavailable('Recunoașterea vocii cere: pip install -e ".[voice]"') from error
                self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8",
                                           download_root=os.environ.get("DOC_CHAT_MODELS") or None)
        return self._model

    def transcribe(self, audio: bytes) -> str:
        if not audio:
            raise ValueError("Înregistrarea e goală.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise ValueError("Înregistrarea depășește 10 MB.")
        model = self._load()
        with tempfile.NamedTemporaryFile(suffix=".audio") as file:
            file.write(audio)
            file.flush()
            segments, _ = model.transcribe(file.name, language=self.language, vad_filter=True, beam_size=5)
            return " ".join(segment.text.strip() for segment in segments).strip()


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True
