"""Local FastAPI application for document search and cited answers."""

import re
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from smartdocai import ollama_api
from smartdocai.retrieval import DocumentStore, is_overview_question


MAX_PDF_BYTES = 20 * 1024 * 1024
WEB_DIR = Path(__file__).parent / "web"
app = FastAPI(title="SmartDocAI", version="2.0")
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@lru_cache(maxsize=1)
def store() -> DocumentStore:
    return DocumentStore()


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    model: str
    document_ids: list[str] = Field(default_factory=list)
    history: list[ChatMessage] = Field(default_factory=list, max_length=6)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status() -> dict[str, object]:
    try:
        local_models = all_ollama_models()
        models = sorted(
            name for name in local_models
            if name != ollama_api.EMBED_MODEL and not name.startswith(f"{ollama_api.EMBED_MODEL}:")
        )
        embedding_ready = any(
            item == ollama_api.EMBED_MODEL or item.startswith(f"{ollama_api.EMBED_MODEL}:")
            for item in local_models
        )
        ollama_online = True
    except (httpx.HTTPError, ValueError, KeyError):
        models, embedding_ready, ollama_online = [], False, False
    return {
        "ollama_online": ollama_online,
        "embedding_ready": embedding_ready,
        "models": models,
        "documents": store().documents(),
    }


def all_ollama_models() -> list[str]:
    response = httpx.get(f"{ollama_api.OLLAMA_HOST}/api/tags", timeout=10, trust_env=False)
    response.raise_for_status()
    return [item["name"] for item in response.json().get("models", [])]


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    try:
        data = await file.read(MAX_PDF_BYTES + 1)
    finally:
        await file.close()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 20 MiB limit")
    try:
        return store().ingest_pdf(data, Path(file.filename or "document.pdf").name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Local embedding model unavailable: {exc}") from exc


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, bool]:
    if not store().delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True}


@app.get("/api/documents/{document_id}/file")
def original_pdf(document_id: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{20}", document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    if document_id not in {item["id"] for item in store().documents()}:
        raise HTTPException(status_code=404, detail="Document not found")
    path = store().upload_dir / f"{document_id}.pdf"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original PDF not available")
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")


@app.post("/api/chat")
def ask(request: ChatRequest) -> dict[str, object]:
    started = perf_counter()
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty")
    try:
        models = ollama_api.installed_models()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Local Ollama server unavailable: {exc}") from exc
    if request.model not in models:
        raise HTTPException(status_code=400, detail="Select a locally installed generation model")

    try:
        overview = is_overview_question(request.question)
        if overview:
            evidence = store().overview(request.document_ids or None, limit=4)
        else:
            evidence = store().search(request.question, request.document_ids or None, limit=4)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Local embedding model unavailable: {exc}") from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=f"Retrieval model unavailable: {exc}") from exc
    retrieved_at = perf_counter()
    if not evidence:
        return {
            "answer": "I cannot find enough evidence in the selected documents.",
            "sources": [],
            "retrieval_ms": round((retrieved_at - started) * 1000, 1),
            "total_ms": round((perf_counter() - started) * 1000, 1),
        }

    history = [message.model_dump() for message in request.history]
    try:
        generated = ollama_api.chat(request.model, request.question, evidence, history, overview)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Local generation model unavailable: {exc}") from exc
    references = {int(value) for value in re.findall(r"\[(\d+)\]", generated)}
    insufficiency = "cannot find enough evidence" in generated.lower()
    if insufficiency:
        answer = "I cannot find enough evidence in the selected documents."
    elif not references or max(references) > len(evidence) or min(references) < 1:
        answer = "I found passages, but the model did not provide a verifiable cited answer. Review the sources below."
    else:
        answer = generated
    return {
        "answer": answer,
        "sources": evidence,
        "retrieval_ms": round((retrieved_at - started) * 1000, 1),
        "total_ms": round((perf_counter() - started) * 1000, 1),
    }
