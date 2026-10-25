# SmartDocAI interview brief

Read this before the interview. Describe the internship work and this public demo separately. Do not claim that features added to this demo were deployed during the internship unless they actually were.

## A 60-second explanation

"SmartDocAI is a locally runnable PDF question-answering system. PyMuPDF extracts page text, an embedding-based chunker groups nearby passages without crossing pages, and Chroma stores `nomic-embed-text` vectors. At query time BM25 finds exact technical terms, dense retrieval finds related wording, Reciprocal Rank Fusion combines their ranks, and a small local cross-encoder reranks candidates. An installed Ollama model answers from four cited passages. FastAPI serves a simple browser interface. The original PDF page is available beside each citation, which matters because text extraction can damage equations and diagrams. I measured the retrieval and answer path on a fixed synthetic set and keep the limitations explicit."

## The request path

1. **Upload:** PyMuPDF extracts each PDF page. The app rejects scanned PDFs with no searchable text and encrypted PDFs.
2. **Chunk:** Sentences and paragraphs are grouped by adjacent `nomic-embed-text` similarity, with a size cap and page boundary. This extra embedding pass makes ingestion slower than fixed-size chunking.
3. **Index:** Chroma persists chunk text, metadata, and dense vectors. BM25 is rebuilt from that text on startup. Chunks retain document ID, filename, and page.
4. **Search:** BM25 and Chroma each retrieve up to 20 candidates. RRF uses ranks so incompatible lexical and cosine scores are not directly compared. A local `ms-marco-MiniLM-L-6-v2` cross-encoder reranks at most 12 fused candidates.
5. **Answer:** The four top passages go to a locally installed Ollama generation model. It returns structured JSON. The server validates source numbers before adding citation markers. A missing or invalid citation produces an uncertainty message.
6. **Display:** The browser renders safe Markdown, KaTeX math, code, tables, and Mermaid diagrams from model output. A citation links to the original PDF, with a rendered original-page preview for visual inspection.

The source code for this path is in [chunking](../smartdocai/chunking.py), [retrieval](../smartdocai/retrieval.py), [Ollama client](../smartdocai/ollama_api.py), [API](../app.py), and [browser code](../web/app.js).

## Why these choices?

| Choice | Why it fits this project | Main trade-off |
| --- | --- | --- |
| Local Ollama | A generation model can run without a paid API; the user chooses among installed models. | CPU inference and cold model switches can be slow. Local operation alone does not prove network isolation. |
| Llama 3.2 3B | It matches the model in the internship resume and can run on modest local hardware. | It missed one answerable paraphrase in the current tiny fixture. |
| Qwen 2.5 3B | Optional local alternative; it did better on the current small fixture, so the UI prefers it when installed. | Ten synthetic questions do not establish superiority on real documents. |
| `nomic-embed-text` | Free local dense representations help with paraphrases. | Exact identifiers can be weak, so BM25 remains useful. An index must be rebuilt after changing embedding models. |
| Chroma | Simple persistent local vector storage with metadata. | No multiuser access control or distributed scaling here. |
| Semantic chunking | Keeps adjacent related text together and cites the source page. | A fixed similarity threshold is a heuristic; PDF reading order and figures can still break it. |
| BM25 + RRF | Exact terms and semantic similarity complement one another; rank fusion avoids score calibration. | Extra retrieval work, and RRF does not guarantee relevance. |
| Cross-encoder | Scores a small shortlist with query-passage interaction. | Adds a model load and CPU latency. It is not a proof of citation support. |
| FastAPI + vanilla JS | A small modular monolith with a usable API and no frontend framework. | UI state and server-side jobs remain basic. |

## What the measurements actually say

The evaluation set has **10 synthetic questions** over two generated three-page manuals: eight answerable and two unanswerable. It includes two paraphrases. The latest local run after the rendering and prompt changes measured:

| Metric | Llama 3.2 3B | Qwen 2.5 3B |
| --- | ---: | ---: |
| Recall@5 / Recall@10 | 1.0 / 1.0 | 1.0 / 1.0 |
| MRR | 1.0 | 1.0 |
| Citation of gold page | 7/8 | 8/8 |
| Exact phrase in answer | 7/8 | 8/8 |
| Abstention on unanswerable questions | 2/2 | 2/2 |
| p50 / p95 query latency | 759.1 / 6805.6 ms | 1024.0 / 9583.8 ms |
| Error rate | 0/10 | 0/10 |

These numbers are a reproducible smoke check, **not** evidence of general aerospace accuracy. The citation metric checks whether the model cited the reference page; it does not verify that every clause is entailed. The answer check is an exact phrase test, not human grading. Latencies depend on model warmth and local hardware. A separate cold model switch took about a minute in one manual test.

Run the same check with `python evaluate.py --model llama3.2:3b` or `--model qwen2.5:3b`. The cases live in [cases.json](../evaluation/cases.json).

## The Gi* equation failure and the honest fix

The uploaded methods PDF has a visually correct equation on page 8, but PyMuPDF's plain text reading order flattened the fraction, sum limits, and radical. A text-only model invented a malformed formula from those tokens. The app now recognizes a formula question when the top passage contains mathematical glyphs from a flattened equation. It shows the original PDF page image and declines to reconstruct the notation. The browser can render **valid LaTeX that a model actually supplies**, but KaTeX does not recover LaTeX from a PDF image. The same original-page preview preserves tables, figures, charts, and flowcharts for human inspection; automatic chart understanding and mathematical OCR are not implemented.

For a specific Gi* formula in an interview, read the original cited page. Do not repeat the malformed formula from the earlier chat output.

## Air-gap and resume wording

An air-gapped deployment has no network path to external systems. This app uses local Ollama and bundles browser libraries, so it has no paid runtime API dependency. Building images, installing Python or npm packages, and pulling model weights still require staging. The current local machine was **not tested under physical or enforced network isolation**. To defend the internship bullet, explain the actual environment and controls used there; do not use this public demo as proof of that deployment.

The resume mentions LangChain and Streamlit because those were in the earlier implementation. This updated public demo uses direct Python modules, FastAPI, and a new browser UI. Say it was a later redesign. The public repo does not verify the resume's 10,000+ chunk scale claim. To substantiate that number, produce the real ingestion count, hardware, storage size, build duration, and retrieval latency from an authorized nonconfidential dataset. Never upload defense material.

Earlier public history included Ollama identity files. The current version untracks them, but the old commits remain public. Replace the exposed identity and review history separately before calling the repository clean.

## Questions to rehearse

**Why hybrid retrieval?** BM25 handles exact names and part numbers; embeddings handle paraphrases. RRF combines rankings without equating their scores. I compare each method and the fusion on a fixed evaluation set before claiming an improvement.

**Why a cross-encoder after RRF?** A cross-encoder reads query and passage together and can rerank a small candidate set more precisely. Running it over every chunk would be too slow, so it only sees at most twelve fused candidates.

**How do you prevent hallucinated citations?** The model sees numbered passages, returns structured source numbers, and the server checks that those numbers exist. This prevents fabricated page labels, but does not prove semantic support; a stronger evaluation would use claim-level human or model-assisted review.

**Why not answer the Gi* formula directly?** PDF text extraction lost two-dimensional notation. An incorrect precise formula is worse than a visible uncertainty. I display the original page and would add a tested math OCR or vision pipeline only after measuring it against reference equations.

**What does "air-gapped" require?** Model files, package wheels, and app assets must be staged, then external egress blocked and verified. Localhost calls alone do not establish an air gap.

**Why did Llama miss an answerable question?** Retrieval found the correct page at rank one, but the small generation model abstained. That separates retrieval failure from answer-generation failure. Qwen handled it in the current fixture; I would expand the real test set before choosing a default for a deployment.

**What would you improve next?** Add OCR and layout-aware extraction for scanned documents and tables, a larger public evaluation set with claim-level citation judgments, and explicit offline deployment tests. Only add those after measuring the current baseline.

## Live demo sequence

1. Upload a synthetic or public text PDF.
2. Ask a factual question and open the cited original page.
3. Ask an unsupported question and show abstention.
4. Ask for a document overview and explain why it uses opening passages.
5. Ask about an equation and explain the original-page preview and limitation.
6. Switch between locally installed models. Mention that the first switch can be slow.

Use your own screenshot after checking that it contains no private document or identity information. The app and this brief do not include a recording or screenshot.
