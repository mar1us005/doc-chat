"""Voice, run locally so recordings and answers never leave the server. Needs the `voice` extra: pip install -e ".[voice]"

- speech to text: faster-whisper (Whisper on CTranslate2), model `large-v3-turbo` by default (`small` is lighter
  but weaker in Romanian); any audio FFmpeg reads (webm/opus from the browser, wav, mp3, ogg)
- text to speech: Piper, Romanian voice `ro_RO-mihai-medium` by default, WAV output
Both models are downloaded once into DOC_CHAT_MODELS.
"""
from __future__ import annotations

import io
import os
import tempfile
import threading
import wave
from pathlib import Path

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_SPEECH_CHARS = 1500


class SpeechUnavailable(RuntimeError):
    pass


class Transcriber:
    def __init__(self, model: str | None = None, language: str | None = None):
        self.model_name = model or os.environ.get("DOC_CHAT_WHISPER_MODEL", "large-v3-turbo")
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


class Speaker:
    def __init__(self, voice: str | None = None, folder: Path | None = None):
        self.voice_name = voice or os.environ.get("DOC_CHAT_VOICE", "ro_RO-mihai-medium")
        self.folder = Path(folder or os.environ.get("DOC_CHAT_MODELS") or "models") / "piper"
        self._voice = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._voice is None:
                try:
                    from piper_tts import PiperVoice
                    from piper_tts.download_voices import download_voice
                except ImportError as error:
                    raise SpeechUnavailable('Vocea sintetizată cere: pip install -e ".[voice]"') from error
                model = self.folder / f"{self.voice_name}.onnx"
                if not model.exists():
                    self.folder.mkdir(parents=True, exist_ok=True)
                    self.voice_name = download_voice(self.voice_name, self.folder)
                    model = self.folder / f"{self.voice_name}.onnx"
                self._voice = PiperVoice.load(model)
        return self._voice

    def speak(self, text: str) -> bytes:
        text = text.strip()
        if not text:
            raise ValueError("Nu am ce citi.")
        if len(text) > MAX_SPEECH_CHARS:
            raise ValueError(f"Textul depășește {MAX_SPEECH_CHARS} de caractere.")
        voice = self._load()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as file:
            voice.synthesize_wav(text, file)
        return buffer.getvalue()


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True
