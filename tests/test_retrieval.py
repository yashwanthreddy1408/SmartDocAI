"""Indexing regression checks without downloading a model."""

from pathlib import Path

import pymupdf

from smartdocai import retrieval


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] if "55" in text else [0.0, 1.0] for text in texts]


class FakeReranker:
    def predict(self, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
        return [1.0 if "55" in text else 0.0 for _, text in pairs]


def make_pdf(page_count: int, title: str = "") -> bytes:
    pdf = pymupdf.open()
    if title:
        pdf.set_metadata({"title": title})
    for number in range(1, page_count + 1):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Inspection procedure on page {number}. Component value {number}.")
    data = pdf.tobytes()
    pdf.close()
    return data


def test_indexes_beyond_old_fifty_chunk_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval, "reranker", lambda: FakeReranker())
    store = retrieval.DocumentStore(tmp_path)

    document = store.ingest_pdf(make_pdf(55), "manual.pdf")

    assert document["chunks"] == 55
    assert document["pages"] == 55
    assert (tmp_path / "uploads" / f"{document['id']}.pdf").exists()
    results = store.search("What is the component value on page 55?")
    assert results[0]["page"] == 55
    assert store.delete_document(str(document["id"])) is True
    assert store.documents() == []
    assert not (tmp_path / "uploads" / f"{document['id']}.pdf").exists()


def test_embedding_error_does_not_insert_zero_vectors(tmp_path: Path, monkeypatch) -> None:
    def fail_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(retrieval, "embed_texts", fail_embed)
    store = retrieval.DocumentStore(tmp_path)
    try:
        store.ingest_pdf(make_pdf(1), "broken.pdf")
    except RuntimeError as exc:
        assert str(exc) == "embedding unavailable"
    else:
        raise AssertionError("Expected embedding failure")
    assert store.collection.count() == 0


def test_same_text_and_filename_are_not_indexed_twice(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    store = retrieval.DocumentStore(tmp_path)

    first = store.ingest_pdf(make_pdf(1, "First metadata"), "manual.pdf")
    second = store.ingest_pdf(make_pdf(1, "Changed metadata"), "manual.pdf")

    assert first["id"] == second["id"]
    assert store.collection.count() == 1


def test_document_overview_uses_opening_passages(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    store = retrieval.DocumentStore(tmp_path)
    document = store.ingest_pdf(make_pdf(6), "manual.pdf")

    assert retrieval.is_overview_question("What is in the document?")
    assert retrieval.is_overview_question("Summarize this document")
    assert not retrieval.is_overview_question("What is the value on page 6?")
    evidence = store.overview([str(document["id"])], limit=4)
    assert [item["page"] for item in evidence] == [1, 2, 3, 4]
