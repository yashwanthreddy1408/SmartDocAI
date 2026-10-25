"""PDF indexing and hybrid search in one local Chroma collection."""

import hashlib
import os
import re
from functools import lru_cache
from heapq import nlargest
from pathlib import Path
from threading import RLock
from typing import Any

import chromadb
import pymupdf
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from smartdocai.chunking import semantic_chunks
from smartdocai.ollama_api import embed_texts


DATA_DIR = Path(os.environ.get("SMARTDOC_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
RERANK_MODEL = Path(os.environ.get(
    "RERANK_MODEL_PATH",
    Path(__file__).resolve().parents[1] / "local_models/ms-marco-MiniLM-L-6-v2",
))


def tokenize(text: str) -> list[str]:
    """Use the same simple tokenization for documents and questions."""
    return re.findall(r"[a-z0-9]+", text.lower())


def is_overview_question(question: str) -> bool:
    """Recognize requests for a document overview rather than a specific fact."""
    normalized = " ".join(question.lower().split())
    return bool(re.search(
        r"\b(summar(?:ize|ise|y)|overview|what (?:is|are) in (?:the|this|these) documents?"
        r"|what (?:does|do) (?:the|this|these) documents? (?:cover|contain|discuss|describe)"
        r"|what (?:is|are) (?:the|this|these) documents? about)\b",
        normalized,
    ))


@lru_cache(maxsize=1)
def reranker() -> Any:
    """Load the local cross-encoder once, instead of once per question."""
    if not RERANK_MODEL.exists():
        raise FileNotFoundError(f"Reranker weights missing: {RERANK_MODEL}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from sentence_transformers import CrossEncoder

    return CrossEncoder(str(RERANK_MODEL))


class DocumentStore:
    """Single-user local index; Chroma persists chunks, BM25 is rebuilt in memory."""

    def __init__(self, path: Path = DATA_DIR) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.upload_dir = path / "uploads"
        self.upload_dir.mkdir(exist_ok=True)
        client = chromadb.PersistentClient(path=str(path / "chroma"), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(name="smartdocai", metadata={"hnsw:space": "cosine"})
        self._lock = RLock()
        self.reload()

    def reload(self) -> None:
        """Restore the lexical index from persistent Chroma documents."""
        with self._lock:
            result = self.collection.get(include=["documents", "metadatas"])
            documents = result.get("documents") or []
            metadatas = result.get("metadatas") or []
            self.rows = [
                {"id": item_id, "text": text, **(metadata or {})}
                for item_id, text, metadata in zip(result["ids"], documents, metadatas, strict=True)
            ]
            self.by_id = {row["id"]: row for row in self.rows}
            self.bm25 = BM25Okapi([tokenize(str(row["text"])) or [""] for row in self.rows]) if self.rows else None

    def documents(self) -> list[dict[str, object]]:
        """Summarize indexed files without a second database."""
        with self._lock:
            summary: dict[str, dict[str, object]] = {}
            for row in self.rows:
                doc_id = str(row["doc_id"])
                if doc_id not in summary:
                    summary[doc_id] = {"id": doc_id, "filename": row["filename"], "pages": 0, "chunks": 0}
                item = summary[doc_id]
                item["pages"] = max(int(item["pages"]), int(row["page"]))
                item["chunks"] = int(item["chunks"]) + 1
            return sorted(summary.values(), key=lambda item: str(item["filename"]).lower())

    def ingest_pdf(self, data: bytes, filename: str) -> dict[str, object]:
        """Extract, semantically chunk, embed, and persist every searchable page."""
        if not data.startswith(b"%PDF-"):
            raise ValueError("The selected file is not a PDF")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise ValueError("Encrypted PDFs are not supported")
                page_texts = [page.get_text("text") for page in pdf]
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise ValueError("Could not read the PDF") from exc
        identity = filename + "\0" + "\f".join(" ".join(text.split()) for text in page_texts)
        doc_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        existing = next((item for item in self.documents() if item["id"] == doc_id), None)
        if existing:
            (self.upload_dir / f"{doc_id}.pdf").write_bytes(data)
            return existing

        pending: list[tuple[str, str, dict[str, str | int]]] = []
        for page_number, page_text in enumerate(page_texts, start=1):
            for index, text in enumerate(semantic_chunks(page_text, embed_texts)):
                pending.append((
                    f"{doc_id}:{page_number}:{index}",
                    text,
                    {"doc_id": doc_id, "filename": filename, "page": page_number},
                ))
        if not pending:
            raise ValueError("No searchable text found; scanned PDFs need OCR")

        try:
            for start in range(0, len(pending), 32):
                batch = pending[start : start + 32]
                texts = [item[1] for item in batch]
                self.collection.upsert(
                    ids=[item[0] for item in batch],
                    documents=texts,
                    metadatas=[item[2] for item in batch],
                    embeddings=embed_texts(texts),
                )
            (self.upload_dir / f"{doc_id}.pdf").write_bytes(data)
        except Exception:
            self.collection.delete(where={"doc_id": doc_id})
            (self.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
            self.reload()
            raise
        self.reload()
        return next(item for item in self.documents() if item["id"] == doc_id)

    def delete_document(self, doc_id: str) -> bool:
        """Delete one file's chunks while retaining other indexed files."""
        if doc_id not in {item["id"] for item in self.documents()}:
            return False
        self.collection.delete(where={"doc_id": doc_id})
        (self.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
        self.reload()
        return True

    def overview(self, doc_ids: list[str] | None = None, limit: int = 4) -> list[dict[str, object]]:
        """Use opening passages, which usually introduce the document's scope."""
        selected = set(doc_ids) if doc_ids else None
        with self._lock:
            rows = [row for row in self.rows if selected is None or row["doc_id"] in selected]
        rows.sort(key=lambda row: (str(row["filename"]).lower(), int(row["page"]), str(row["id"])))
        return rows[:limit]

    def search(self, question: str, doc_ids: list[str] | None = None, limit: int = 5) -> list[dict[str, object]]:
        """Fuse BM25 and dense ranks, then rerank the small candidate set."""
        with self._lock:
            if not self.rows:
                return []
            rows = list(self.rows)
            bm25 = self.bm25
            by_id = dict(self.by_id)
        selected = set(doc_ids) if doc_ids else None
        lexical: list[str] = []
        tokens = tokenize(question)
        if tokens and bm25 is not None:
            scores = bm25.get_scores(tokens)
            lexical = [
                rows[index]["id"]
                for index in nlargest(
                    20,
                    (i for i, row in enumerate(rows) if selected is None or row["doc_id"] in selected),
                    key=lambda i: scores[i],
                )
                if scores[index] > 0
            ]
        query_args: dict[str, object] = {
            "query_embeddings": embed_texts([question]),
            "n_results": min(20, len(rows)),
            "include": ["distances"],
        }
        if selected:
            query_args["where"] = {"doc_id": {"$in": list(selected)}}
        dense_result = self.collection.query(**query_args)
        dense = dense_result["ids"][0]
        fused: dict[str, float] = {}
        for ranking in (lexical, dense):
            for rank, item_id in enumerate(ranking, start=1):
                fused[item_id] = fused.get(item_id, 0.0) + 1 / (60 + rank)
        candidates = sorted(fused, key=fused.__getitem__, reverse=True)[:12]
        if not candidates:
            return []
        scores = reranker().predict([(question, by_id[item_id]["text"]) for item_id in candidates], batch_size=12)
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: float(pair[1]), reverse=True)
        return [
            {**by_id[item_id], "rerank_score": float(score), "rrf_score": fused[item_id]}
            for item_id, score in ranked[:limit]
        ]
