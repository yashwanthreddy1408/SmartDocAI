# SmartDocAI

> `Local PDF question answering with Ollama embeddings, Chroma retrieval and reranking.`

### 🏗️ System Architecture

```mermaid
%%{init: {'theme': 'dark'}}%%
flowchart TD
    PDF["PDF upload"] --> EX["PyMuPDF extraction"] --> CH["LangChain text chunks"]
    CH --> EMB["Ollama nomic embedding request"] --> DB["Chroma index"]
    Q["Streamlit question"] --> QE["Query embedding"] --> RET["Candidate retrieval"]
    DB --> RET
    RET --> RANK["Local cross-encoder reranking"]
    RANK --> CTX["Evidence context"] --> GEN["Local Ollama llama3.2 generation"]
    GEN --> UI["Streamlit answer"]
    HOST["Deployment prerequisite: correct Ollama hostname"] -.-> EMB
    HOST -.-> QE
```

### 🛠️ Production Stack

Python · Streamlit · LangChain · ChromaDB · Ollama · sentence-transformers · PyMuPDF · Docker Compose

### ⚡ Key Engineering Capabilities

- Document chunks are retrieved from a local vector store.
- A local cross-encoder reranks candidate evidence.
- The application is packaged with an Ollama service for local inference.

### 🚀 Deployment and Local Setup

Run from the repository root after cloning:

```bash
git clone https://github.com/ryash14/SmartDocAI.git
cd SmartDocAI
docker compose build
docker compose up
```

Open http://localhost:8501 after staging Ollama models and `local_models/ms-marco-MiniLM-L-6-v2`. The application currently hard-codes `localhost:11434` for embedding calls, while Compose places Ollama in another container. Correct that endpoint to the service hostname before expecting Compose retrieval to work; setting `OLLAMA_HOST` alone does not replace a hard-coded URL. Runtime can be offline only after dependencies and all weights are staged. This is a deployment prototype, not a verified air-gap package.

### Source Map

- [app.py](app.py)
- [docker-compose.yml](docker-compose.yml)
- [Dockerfile](Dockerfile)
