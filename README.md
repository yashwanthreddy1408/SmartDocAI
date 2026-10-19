# SmartDocAI

SmartDocAI is a local PDF question-answering prototype using Ollama, Chroma and a cross-encoder reranker.

The project demonstrates the full retrieval path on a personal machine: extract a PDF, embed chunks, retrieve candidates, rerank evidence and stream a locally generated answer. Its value is an inspectable local integration rather than a claimed production deployment.

[Preview](#application-preview) · [Quick start](#quick-start) · [Architecture](#architecture-and-request-flow) · [Development](#development) · [Contributing](CONTRIBUTING.md)

## Application preview

![SmartDocAI document question answering](docs/screenshots/document-question-answering.png)

Archived Q&A view from the project portfolio. The displayed model output is illustrative and does not establish retrieval accuracy or performance.

[Screenshot notes](docs/screenshots/README.md)

## Capabilities

| Workflow | Result |
|---|---|
| Ingest a PDF | Extract and split text, then replace the active local collection. |
| Select evidence | Retrieve candidate chunks and rerank the passages locally. |
| Generate an answer | Stream an Ollama response from the selected document context. |

## Quick start

Install Docker/Compose and stage the Ollama models and local cross-encoder weights. Before using Compose, replace the embedding URL hard-coded as `localhost:11434` in `app.py` with the Ollama service hostname. `OLLAMA_HOST` does not rewrite that literal URL.

From a fresh checkout:

```bash
git clone https://github.com/ryash14/SmartDocAI.git
cd SmartDocAI
docker compose build
docker compose up
```

Open http://localhost:8501 after staging Ollama models and `local_models/ms-marco-MiniLM-L-6-v2`. The application currently hard-codes `localhost:11434` for embedding calls, while Compose places Ollama in another container. Correct that endpoint to the service hostname before expecting Compose retrieval to work; setting `OLLAMA_HOST` alone does not replace a hard-coded URL. Runtime can be offline only after dependencies and all weights are staged. This is a deployment prototype, not a verified air-gap package.

## Runtime checks

Verify the components independently before asking a document question:

1. Confirm that the Ollama instance contains `nomic-embed-text:latest` and `llama3.2:3b`.
2. Confirm that the cross-encoder files are present under `local_models/ms-marco-MiniLM-L-6-v2`.
3. Check that the embedding URL is reachable from the Streamlit process, including from inside its container.
4. Upload a short PDF containing a known sentence and inspect whether retrieval returns that content.

The collection is replaced when a new document is uploaded, and only the first 50 chunks are indexed. A long-document demonstration must account for that cap rather than assuming that every page was searched.

## Architecture and request flow

1. Upload a PDF. PyMuPDF extracts pages and the text splitter creates overlapping chunks.
2. The application replaces the active Chroma collection with up to the first 50 chunks.
3. A question retrieves up to 10 candidates; the cross-encoder selects three passages.
4. The chosen evidence is sent to `llama3.2:3b` through Ollama and streamed to Streamlit.

### Component model

```mermaid
flowchart TB
    PDF["PDF upload"] --> Ingest["Extract and split: first 50 chunks"]
    Ingest --> Embed["Ollama nomic embeddings"]
    Embed --> DB[("Active Chroma collection")]
    Question["Question"] --> Retrieve["Top 10 candidate chunks"]
    DB --> Retrieve
    Retrieve --> Rerank["Local cross-encoder: top 3"]
    Rerank --> LLM["Ollama llama3.2:3b"]
    LLM --> UI["Streamlit answer stream"]
```

### Engineering decisions

The custom embedding function calls `nomic-embed-text:latest`; the reranker loads a local `ms-marco-MiniLM-L-6-v2` directory. Document upload replaces the existing collection, so this is a single active-document workflow rather than an isolated multiuser document store.

Embedding errors currently fall back to zero vectors. That keeps processing moving but can invalidate retrieval quality. Fixing error propagation is necessary before relying on results. Staged local models enable offline inference only after the complete dependency and model setup has been prepared.

## Implementation

**Stack:** Python · Streamlit · LangChain · ChromaDB · Ollama · sentence-transformers · PyMuPDF · Docker Compose.

- [app.py](app.py)
- [docker-compose.yml](docker-compose.yml)
- [Dockerfile](Dockerfile)

## Development

There is no complete automated verification command documented for this application. Start the affected component, use a small synthetic input and inspect its output before changing integrations. The contribution guide describes the evidence expected in a pull request.

## Contributing and support

Report reproducible bugs or propose changes through [GitHub Issues](https://github.com/ryash14/SmartDocAI/issues). Include the relevant environment and a small example rather than private datasets or credentials. See [contributing](CONTRIBUTING.md), [security reporting](SECURITY.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## License

No repository-wide license is currently provided. Third-party components, models and datasets retain their own terms.
