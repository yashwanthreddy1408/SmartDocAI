"""HTTP contract checks with local model calls replaced by fakes."""

from fastapi.testclient import TestClient

import app as api


class FakeStore:
    def documents(self) -> list[dict[str, object]]:
        return [{"id": "one", "filename": "manual.pdf", "pages": 1, "chunks": 1}]

    def search(self, _question: str, _doc_ids: list[str] | None, limit: int) -> list[dict[str, object]]:
        return [{"id": "chunk", "doc_id": "one", "filename": "manual.pdf", "page": 1, "text": "Inspect the actuator."}]


def test_chat_returns_page_source_and_timing(monkeypatch) -> None:
    monkeypatch.setattr(api, "store", lambda: FakeStore())
    monkeypatch.setattr(api.ollama_api, "installed_models", lambda: ["llama3.2:3b"])
    monkeypatch.setattr(api.ollama_api, "chat", lambda *_args: "Inspect the actuator [1].")

    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={"question": "What do I inspect?", "model": "llama3.2:3b"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Inspect the actuator [1]."
    assert response.json()["sources"][0]["page"] == 1
    assert response.json()["total_ms"] >= 0


def test_uncited_model_answer_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(api, "store", lambda: FakeStore())
    monkeypatch.setattr(api.ollama_api, "installed_models", lambda: ["llama3.2:3b"])
    monkeypatch.setattr(api.ollama_api, "chat", lambda *_args: "Inspect the actuator.")

    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={"question": "What do I inspect?", "model": "llama3.2:3b"})

    assert response.status_code == 200
    assert "did not provide a verifiable cited answer" in response.json()["answer"]


def test_flattened_formula_uses_original_page(monkeypatch) -> None:
    class FormulaStore(FakeStore):
        def search(self, _question: str, _doc_ids: list[str] | None, limit: int) -> list[dict[str, object]]:
            return [{"id": "equation", "doc_id": "one", "filename": "manual.pdf", "page": 2,
                     "text": "Gi* = j=1 n ∑ w_ij x_j / S"}]

    monkeypatch.setattr(api, "store", lambda: FormulaStore())
    monkeypatch.setattr(api.ollama_api, "installed_models", lambda: ["llama3.2:3b"])

    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={"question": "What is the Gi* formula?", "model": "llama3.2:3b"})

    assert response.status_code == 200
    assert response.json()["visual_required"] is True
    assert "original page preview" in response.json()["answer"]
    assert len(response.json()["sources"]) == 1
