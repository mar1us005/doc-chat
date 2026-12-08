"""Real speech to text: a Romanian question synthesized with espeak-ng is transcribed by Whisper and then answered.
Runs only with DOC_CHAT_REAL_VOICE=1 and DOC_CHAT_VOICE_SAMPLE pointing to the audio (prepared in CI)."""
import os
from pathlib import Path

import pytest

if os.environ.get("DOC_CHAT_REAL_VOICE") != "1":
    pytest.skip("modelul Whisper rulează doar cu DOC_CHAT_REAL_VOICE=1", allow_module_level=True)

from doc_chat.search import tokens  # noqa: E402
from doc_chat.speech import Transcriber  # noqa: E402
from doc_chat.store import Library  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def test_spoken_question_is_transcribed_and_answered(tmp_path):
    text = Transcriber().transcribe(Path(os.environ["DOC_CHAT_VOICE_SAMPLE"]).read_bytes())
    print(f"::notice title=transcriere::{text}")
    assert {"concediu", "zile"} & set(tokens(text)) or "concedi" in "".join(tokens(text))
    library = Library(tmp_path)
    library.add((SAMPLES / "regulament-intern.md").read_bytes(), "regulament-intern.md")
    assert "28 de zile" in library.ask(text).text
