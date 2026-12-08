"""Real voice round trip, all local: Piper reads a Romanian question aloud, Whisper turns the audio back into text and
the library answers it. Needs the model downloads, so it runs only with DOC_CHAT_REAL_VOICE=1 (in CI)."""
import os
from pathlib import Path

import pytest

if os.environ.get("DOC_CHAT_REAL_VOICE") != "1":
    pytest.skip("modelele de voce rulează doar cu DOC_CHAT_REAL_VOICE=1", allow_module_level=True)

from doc_chat.search import tokens  # noqa: E402
from doc_chat.speech import Speaker, Transcriber  # noqa: E402
from doc_chat.store import Library  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.parametrize("question, expected", [
    ("Câte zile de concediu am?", "28 de zile"),
    ("Cât durează garanția la mouse?", "12 luni"),
])
def test_spoken_question_is_transcribed_and_answered(tmp_path, question, expected):
    audio = Speaker().speak(question)
    assert audio[:4] == b"RIFF" and len(audio) > 20_000
    text = Transcriber().transcribe(audio)
    print(f"::notice title=transcriere::{question} → {text}")
    assert len(set(tokens(text)) & set(tokens(question))) >= 2
    library = Library(tmp_path)
    for path in sorted(SAMPLES.glob("*.md")):
        library.add(path.read_bytes(), path.name)
    assert expected in library.ask(text).text
