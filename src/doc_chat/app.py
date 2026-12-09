"""Web app: upload documents, ask questions, get answers with sources."""
from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import speech
from .agent import Agent
from .answer import AIError
from .documents import UnsupportedDocument
from .store import Library

MAX_FILE_BYTES = 20 * 1024 * 1024
STATIC = Path(__file__).parent / "static"


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


class Spoken(BaseModel):
    text: str = Field(min_length=1, max_length=speech.MAX_SPEECH_CHARS)


def create_app(library: Library | None = None, agent: Agent | None = None,
               transcriber: speech.Transcriber | None = None, speaker: speech.Speaker | None = None) -> FastAPI:
    app = FastAPI(title="Doc Chat", version="1.1.0")
    app.state.library = library or Library()
    if agent is None:
        agent = Agent(lambda question: app.state.library.retriever().search(question, 4))
        if os.environ.get("DOC_CHAT_AGENT") == "langchain":
            from .langchain_agent import LangChainAgent

            agent = LangChainAgent(agent)
    app.state.agent = agent
    app.state.transcriber = transcriber or speech.Transcriber()
    app.state.speaker = speaker or speech.Speaker()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/documents")
    def documents() -> list[dict]:
        return [{"name": name, "chunks": count} for name, count in sorted(app.state.library.documents().items())]

    @app.post("/api/documents")
    async def upload(files: list[UploadFile] = File(...)) -> list[dict]:
        added = []
        for upload in files:
            content = await upload.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(413, f"{upload.filename}: fișierul depășește 20 MB.")
            try:
                count = app.state.library.add(content, upload.filename or "")
                added.append({"name": Path(upload.filename or "").name, "chunks": count})
            except UnsupportedDocument as error:
                raise HTTPException(422, str(error)) from error
        return added

    @app.delete("/api/documents/{name}")
    def delete(name: str) -> dict:
        if not app.state.library.remove(name):
            raise HTTPException(404, "Documentul nu există.")
        return {"deleted": name}

    @app.get("/api/status")
    def status() -> dict:
        return {"search": app.state.library.search, "agent": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "voice": transcriber is not None or speech.available(), "speak": speaker is not None or speech.available()}

    @app.post("/api/agent")
    def agent_ask(question: Question) -> dict:
        try:
            return asdict(app.state.agent.ask(question.question))
        except AIError as error:
            raise HTTPException(502 if os.environ.get("ANTHROPIC_API_KEY") else 503, str(error)) from error

    @app.post("/api/transcribe")
    async def transcribe(audio: UploadFile = File(...)) -> dict:
        content = await audio.read(speech.MAX_AUDIO_BYTES + 1)
        try:
            return {"text": app.state.transcriber.transcribe(content)}
        except speech.SpeechUnavailable as error:
            raise HTTPException(501, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/speak")
    def speak(text: Spoken) -> Response:
        try:
            return Response(app.state.speaker.speak(text.text), media_type="audio/wav")
        except speech.SpeechUnavailable as error:
            raise HTTPException(501, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/ask")
    def ask(question: Question) -> dict:
        try:
            return asdict(app.state.library.ask(question.question))
        except AIError as error:
            raise HTTPException(502, str(error)) from error

    return app


app = create_app()
