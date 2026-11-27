# Agentic RAG Pipeline

A fully grounded Retrieval-Augmented Generation (RAG) pipeline built with **FastAPI**, **ChromaDB**, **all-MiniLM-L6-v2**, and **Google Gemini (`ChatGoogleGenerativeAI`)** — featuring document chunk inspection, citation-verified Q&A with explicit abstention, and side-by-side retrieval configuration evaluation.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11+, FastAPI |
| Document Parsing | `pypdf` (`.pdf`), UTF-8 loader (`.md`, `.txt`) |
| Embeddings | `all-MiniLM-L6-v2` via `sentence-transformers` |
| Vector DB | ChromaDB |
| LLM | Google Gemini via `ChatGoogleGenerativeAI` (`GOOGLE_API_KEY` from `.env`) |
| Frontend | Vanilla HTML / CSS / JS (3-tab UI served at `/`) |

## Setup

```bash
# 1. Create & activate virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env   # (or `cp .env.example .env` on Linux/Mac)
# Edit .env and set your real GOOGLE_API_KEY

# 4. Run the server
uvicorn backend.main:app --reload
# Open http://127.0.0.1:8000 in your browser
```

## Running Tests

```bash
pytest -v
```

The test suite (`tests/test_rag.py`) uses a **mock LLM provider** and ephemeral/fake embeddings so all tests run deterministically without real API keys or network access.

### Test Coverage

| Test Group | What it verifies |
|------------|-----------------|
| `TestChunking` | `.txt`/`.md`/`.pdf` loading, `chunk_id`/`source`/`page` metadata, chunk overlap, re-upload deduplication |
| `TestCitationValidation` | Valid retrieved `chunk_id` citations preserved; hallucinated `chunk_id`s stripped; all-invalid citations force abstention |
| `TestAbstention` | Explicit abstention propagation, empty-retrieval abstention without LLM call, Gemini block-list content parsing |
| `TestMalformedJSON` | Garbled text & non-dict JSON handled gracefully; markdown-fenced JSON parsed |
| `TestProviderTimeout` | `TimeoutError` / provider timeout handled gracefully with `abstained=True` and `latency_ms` |
| `TestMissingDocumentsAndEvaluation` | Missing files, unsupported uploads (HTTP 400), empty queries (HTTP 400), empty file/chunk state, missing eval corpus, and full 350-char vs 900-char evaluation benchmark |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/upload` | Upload `.pdf`, `.md`, or `.txt` → split into overlapping chunks and index in ChromaDB |
| `GET` | `/files` | List uploaded files and chunk counts |
| `DELETE` | `/files/{filename}` | Delete an uploaded document and its indexed chunks |
| `GET` | `/chunks` | List chunks (`chunk_id`, `source`, `page`, `char_count`, `preview`, `text`), optional `?source=` filter |
| `POST` | `/query` | Grounded Q&A → `{answer, abstained, citations, retrieved_passages, latency_ms}` |
| `POST` | `/evaluate` | Benchmarks `350-char chunks (k=3)` vs `900-char chunks (k=3)` on `data/eval_dataset.json`, reporting Recall@3, Citation Validity, Abstention Accuracy, Average Latency, and per-question results |
| `GET` | `/` | Serves the 3-tab frontend UI |

## AI Coding Tools Disclosure & Verification

This repository was developed with the assistance of AI coding tools (Antigravity / Gemini / Claude). All generated code was verified as follows:

- **Static & Unit Verification:** Ran `pytest -v` (with mock LLM responses, fake/ephemeral embeddings, and mocked PDF readers) to verify chunking, citation validation, abstention, malformed JSON handling, provider timeouts, missing-document errors, and the 2-config evaluation pipeline.
- **Integration Verification:** Tested real `.pdf`, `.md`, and `.txt` ingestion into ChromaDB (`all-MiniLM-L6-v2`), verified live `ChatGoogleGenerativeAI` responses against the Gemini API, and tested the FastAPI HTTP endpoints and 3-tab UI in the local environment.

## Shortcuts Taken

1. **Synchronous ingestion in upload endpoint (offloaded to threadpool)** — `POST /upload` completes chunking and embedding before returning, rather than using a distributed background job queue; this keeps the UI immediate for small-to-medium documents.
2. **Evaluation corpus defaults to `sample_docs/`** — `POST /evaluate` builds isolated ephemeral ChromaDB indices from `sample_docs/` (falling back to `data/documents/` if `sample_docs/` is empty) so benchmark runs against `data/eval_dataset.json` are reproducible regardless of what ad-hoc PDFs were uploaded for Q&A, and Recall@3 matches `expected_source` + `expected_keywords` when `expected_chunk_ids` vary across chunk sizes.
3. **No user authentication** — designed for local single-user execution; add API auth and rate limiting before deploying publicly.
4. **In-process singleton embeddings** — `all-MiniLM-L6-v2` is cached once in-process via `@lru_cache(maxsize=1)` rather than served by a separate embedding microservice.
