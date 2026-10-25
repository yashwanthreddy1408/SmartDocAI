"""Local model responses must never become unsupported answers."""

from smartdocai import ollama_api


def test_malformed_model_response_is_not_presented_as_an_answer(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            return {"message": {"content": "not valid JSON"}}

    monkeypatch.setattr(ollama_api.httpx, "post", lambda *_args, **_kwargs: FakeResponse())
    answer = ollama_api.chat(
        "llama3.2:3b",
        "What is the interval?",
        [{"filename": "manual.pdf", "page": 1, "text": "Inspect every 200 hours."}],
        [],
    )

    assert "did not provide a verifiable cited answer" in answer
