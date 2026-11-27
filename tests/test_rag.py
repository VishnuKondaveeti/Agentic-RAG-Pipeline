"""
Pytest suite for the Agentic RAG Pipeline.

Uses a mock LLM provider and isolated temp directories / fake embeddings so
tests run deterministically and fast without external network calls or API keys.
"""

import json
import os
from unittest.mock import MagicMock, patch

import chromadb
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_llm(response_text: str):
    """Return a mock LLM whose .invoke() returns an AIMessage with *response_text*."""
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content=response_text)
    return llm


def _make_mock_retriever(docs: list[Document]):
    """Return a mock retriever whose .invoke() returns *docs*."""
    ret = MagicMock()
    ret.invoke.return_value = docs
    return ret


SAMPLE_DOCS = [
    Document(
        page_content="Retrieval-Augmented Generation combines LLMs with external knowledge.",
        metadata={"chunk_id": "doc.md::chunk_0", "source": "doc.md", "page": 1},
    ),
    Document(
        page_content="ChromaDB stores vector embeddings for similarity search.",
        metadata={"chunk_id": "doc.md::chunk_1", "source": "doc.md", "page": 1},
    ),
    Document(
        page_content="The pipeline uses all-MiniLM-L6-v2 for embeddings.",
        metadata={"chunk_id": "doc.md::chunk_2", "source": "doc.md", "page": 2},
    ),
]


# ---------------------------------------------------------------------------
# 1. Chunking & Ingestion
# ---------------------------------------------------------------------------

class TestChunking:
    def test_ingest_txt_and_md_chunks_metadata(self, tmp_path):
        """Ingesting .txt and .md files creates overlapping chunks with metadata."""
        from backend.core import ingestion

        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("Alpha beta gamma delta. " * 80, encoding="utf-8")

        md_file = tmp_path / "guide.md"
        md_file.write_text("# Heading\n\n" + "Grounded citation details. " * 60, encoding="utf-8")

        fake_emb = FakeEmbeddings(size=384)
        ephemeral = chromadb.EphemeralClient()

        from langchain_chroma import Chroma
        store = Chroma(
            client=ephemeral,
            collection_name="test_ingest_col",
            embedding_function=fake_emb,
        )

        with patch.object(ingestion, "get_vectorstore", return_value=store):
            txt_chunks = ingestion.ingest_file(str(txt_file), chunk_size=200, chunk_overlap=40)
            md_chunks = ingestion.ingest_file(str(md_file), chunk_size=200, chunk_overlap=40)

        assert len(txt_chunks) >= 2
        assert len(md_chunks) >= 2
        for i, c in enumerate(txt_chunks):
            assert c["chunk_id"] == f"notes.txt::chunk_{i}"
            assert c["source"] == "notes.txt"
            assert c["page"] == 1
        assert md_chunks[0]["source"] == "guide.md"

        # Re-ingesting the same file should not duplicate chunks
        with patch.object(ingestion, "get_vectorstore", return_value=store):
            txt_chunks_again = ingestion.ingest_file(str(txt_file), chunk_size=200, chunk_overlap=40)
            listed = ingestion.list_chunks(source="notes.txt")
        assert len(listed) == len(txt_chunks_again)

    def test_ingest_pdf_extracts_page_metadata(self, tmp_path):
        """Loading a .pdf preserves 1-based page numbers and chunk metadata."""
        from backend.core import ingestion

        pdf_path = tmp_path / "dummy.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 dummy")

        fake_page_1 = MagicMock()
        fake_page_1.extract_text.return_value = "Page one content. " * 30
        fake_page_2 = MagicMock()
        fake_page_2.extract_text.return_value = "Page two content. " * 30

        fake_reader = MagicMock()
        fake_reader.pages = [fake_page_1, fake_page_2]

        with patch("backend.core.ingestion.PdfReader", return_value=fake_reader):
            docs = ingestion.load_file_documents(str(pdf_path))

        assert len(docs) == 2
        assert docs[0].metadata == {"source": "dummy.pdf", "page": 1}
        assert docs[1].metadata == {"source": "dummy.pdf", "page": 2}

        splits = ingestion.split_documents_with_metadata(
            docs, source_name="dummy.pdf", chunk_size=350, chunk_overlap=50
        )
        assert len(splits) >= 2
        assert splits[0].metadata["chunk_id"] == "dummy.pdf::chunk_0"
        assert {s.metadata["page"] for s in splits} == {1, 2}

    def test_overlap_between_chunks(self):
        """Consecutive chunks share overlapping text."""
        from backend.core.ingestion import split_documents_with_metadata

        content = " ".join(f"word{i}" for i in range(200))
        docs = [Document(page_content=content, metadata={"source": "test.txt", "page": 1})]
        splits = split_documents_with_metadata(
            docs, source_name="test.txt", chunk_size=100, chunk_overlap=30
        )

        assert len(splits) >= 3
        for i in range(len(splits) - 1):
            tail = splits[i].page_content[-20:]
            assert tail in splits[i + 1].page_content or (
                splits[i].page_content[-10:] in splits[i + 1].page_content[:50]
            )


# ---------------------------------------------------------------------------
# 2. Citation Validation
# ---------------------------------------------------------------------------

class TestCitationValidation:
    def test_valid_citations_kept(self):
        """Citations matching retrieved chunk_ids are kept."""
        from backend.core.agent import AgenticRAG

        good_json = json.dumps({
            "answer": "RAG combines LLMs with retrieval.",
            "abstained": False,
            "citations": [
                {"chunk_id": "doc.md::chunk_0", "snippet": "combines LLMs"},
                {"chunk_id": "doc.md::chunk_1", "snippet": "vector embeddings"},
            ],
        })
        agent = AgenticRAG(llm=_make_mock_llm(good_json), retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("What is RAG?")
        assert result["abstained"] is False
        assert len(result["citations"]) == 2
        assert {c["chunk_id"] for c in result["citations"]} == {
            "doc.md::chunk_0",
            "doc.md::chunk_1",
        }
        assert len(result["retrieved_passages"]) == 3
        assert isinstance(result["latency_ms"], float)

    def test_invalid_citations_filtered(self):
        """Citations with chunk_ids NOT in retrieved set are dropped."""
        from backend.core.agent import AgenticRAG

        bad_json = json.dumps({
            "answer": "Some answer.",
            "abstained": False,
            "citations": [
                {"chunk_id": "doc.md::chunk_0", "snippet": "good"},
                {"chunk_id": "FAKE::chunk_99", "snippet": "hallucinated"},
            ],
        })
        agent = AgenticRAG(llm=_make_mock_llm(bad_json), retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("Tell me something")
        assert result["abstained"] is False
        assert len(result["citations"]) == 1
        assert result["citations"][0]["chunk_id"] == "doc.md::chunk_0"

    def test_all_invalid_citations_forces_abstention(self):
        """If every returned citation is fabricated, the agent abstains."""
        from backend.core.agent import AgenticRAG

        hallucinated = json.dumps({
            "answer": "Made-up answer.",
            "abstained": False,
            "citations": [{"chunk_id": "NONEXISTENT::chunk_0", "snippet": "fake"}],
        })
        agent = AgenticRAG(llm=_make_mock_llm(hallucinated), retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("What happened?")
        assert result["abstained"] is True
        assert result["citations"] == []


# ---------------------------------------------------------------------------
# 3. Abstention & Gemini Block-List Content
# ---------------------------------------------------------------------------

class TestAbstention:
    def test_model_abstains(self):
        """When the LLM signals abstained=true, citations are empty and abstained=True."""
        from backend.core.agent import AgenticRAG

        abstain_json = json.dumps({
            "answer": "I don't have enough information to answer this question.",
            "abstained": True,
            "citations": [],
        })
        agent = AgenticRAG(llm=_make_mock_llm(abstain_json), retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("What is the recipe for chocolate cake?")
        assert result["abstained"] is True
        assert result["citations"] == []

    def test_no_docs_means_abstain(self):
        """When there are no retrieved documents, the agent abstains without calling LLM."""
        from backend.core.agent import AgenticRAG

        llm = _make_mock_llm("{}")
        agent = AgenticRAG(llm=llm, retriever=_make_mock_retriever([]))

        result = agent.run("Anything?")
        assert result["abstained"] is True
        assert result["retrieved_passages"] == []
        llm.invoke.assert_not_called()

    def test_gemini_block_list_content_parsed(self):
        """Handles list-of-blocks AIMessage.content returned by newer Gemini models."""
        from backend.core.agent import AgenticRAG

        llm = MagicMock()
        llm.invoke.return_value = AIMessage(
            content=[
                {"type": "thinking", "thinking": "internal thoughts"},
                {
                    "type": "text",
                    "text": json.dumps({
                        "answer": "ChromaDB stores embeddings.",
                        "abstained": False,
                        "citations": [{"chunk_id": "doc.md::chunk_1", "snippet": "vector embeddings"}],
                    }),
                },
            ]
        )
        agent = AgenticRAG(llm=llm, retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("What does ChromaDB store?")
        assert result["abstained"] is False
        assert result["answer"] == "ChromaDB stores embeddings."
        assert len(result["citations"]) == 1


# ---------------------------------------------------------------------------
# 4. Malformed JSON from Model
# ---------------------------------------------------------------------------

class TestMalformedJSON:
    def test_garbled_output(self):
        """If the model returns non-JSON, the agent abstains gracefully."""
        from backend.core.agent import AgenticRAG

        agent = AgenticRAG(
            llm=_make_mock_llm("Sure! Here's the answer: not json at all"),
            retriever=_make_mock_retriever(SAMPLE_DOCS),
        )

        result = agent.run("test")
        assert result["abstained"] is True
        assert "malformed" in result["answer"].lower()

    def test_json_inside_markdown_fence(self):
        """JSON wrapped in ```json ... ``` fences is still parsed."""
        from backend.core.agent import AgenticRAG

        fenced = '```json\n{"answer":"yes","abstained":false,"citations":[]}\n```'
        agent = AgenticRAG(llm=_make_mock_llm(fenced), retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("test")
        assert result["abstained"] is False
        assert result["answer"] == "yes"

    def test_non_dict_json_handled_gracefully(self):
        """Valid JSON that is a list instead of a dict is treated as malformed."""
        from backend.core.agent import AgenticRAG

        agent = AgenticRAG(
            llm=_make_mock_llm('["not", "an", "object"]'),
            retriever=_make_mock_retriever(SAMPLE_DOCS),
        )

        result = agent.run("test")
        assert result["abstained"] is True
        assert "malformed" in result["answer"].lower()


# ---------------------------------------------------------------------------
# 5. Provider Timeout
# ---------------------------------------------------------------------------

class TestProviderTimeout:
    def test_timeout_handled(self):
        """If the LLM raises TimeoutError, the agent returns a graceful abstention."""
        from backend.core.agent import AgenticRAG

        llm = MagicMock()
        llm.invoke.side_effect = TimeoutError("Provider timed out")
        agent = AgenticRAG(llm=llm, retriever=_make_mock_retriever(SAMPLE_DOCS))

        result = agent.run("test")
        assert result["abstained"] is True
        assert "timed out" in result["answer"].lower()
        assert isinstance(result["latency_ms"], float)

    def test_503_retries_once_with_backoff_and_succeeds(self):
        """Transient 503 UNAVAILABLE sleeps 1.5s, retries once, and succeeds."""
        from backend.core.agent import AgenticRAG

        good_msg = AIMessage(content=json.dumps({
            "answer": "RAG uses ChromaDB.",
            "abstained": False,
            "citations": [{"chunk_id": "doc.md::chunk_1", "snippet": "ChromaDB"}],
        }))
        llm = MagicMock()
        llm.invoke.side_effect = [
            RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand."),
            good_msg,
        ]
        agent = AgenticRAG(llm=llm, retriever=_make_mock_retriever(SAMPLE_DOCS))

        with patch("backend.core.agent.time.sleep") as mock_sleep:
            result = agent.run("What does RAG use?")

        mock_sleep.assert_called_once_with(1.5)
        assert llm.invoke.call_count == 2
        assert result["abstained"] is False
        assert result["answer"] == "RAG uses ChromaDB."
        assert len(result["citations"]) == 1

    def test_503_falls_back_to_alternate_flash_model(self):
        """If primary model keeps returning 503 after retry, falls back to alternate Flash model."""
        from backend.core.agent import AgenticRAG

        primary_llm = MagicMock()
        primary_llm.model = "gemini-3.5-flash-lite"
        primary_llm.invoke.side_effect = RuntimeError("503 UNAVAILABLE: high demand")

        fallback_llm = MagicMock()
        fallback_llm.invoke.return_value = AIMessage(content=json.dumps({
            "answer": "Fallback succeeded.",
            "abstained": False,
            "citations": [{"chunk_id": "doc.md::chunk_0", "snippet": "external knowledge"}],
        }))

        def fake_get_llm(model=None, timeout=None):
            if model is None or model == "gemini-3.5-flash-lite":
                return primary_llm
            return fallback_llm

        with patch("backend.core.agent._get_llm", side_effect=fake_get_llm), \
             patch("backend.core.agent.time.sleep") as mock_sleep:
            agent = AgenticRAG(retriever=_make_mock_retriever(SAMPLE_DOCS))
            result = agent.run("What is RAG?")

        mock_sleep.assert_called_once_with(1.5)
        assert primary_llm.invoke.call_count == 2
        assert fallback_llm.invoke.call_count == 1
        assert result["abstained"] is False
        assert result["answer"] == "Fallback succeeded."

    def test_503_all_fallbacks_exhausted_abstains_gracefully(self):
        """If primary and all fallback models return 503, agent abstains gracefully."""
        from backend.core.agent import AgenticRAG

        failing_llm = MagicMock()
        failing_llm.model = "gemini-3.5-flash-lite"
        failing_llm.invoke.side_effect = RuntimeError("503 UNAVAILABLE: overloaded")

        with patch("backend.core.agent._get_llm", return_value=failing_llm), \
             patch("backend.core.agent.time.sleep") as mock_sleep:
            agent = AgenticRAG(retriever=_make_mock_retriever(SAMPLE_DOCS))
            result = agent.run("What is RAG?")

        mock_sleep.assert_called_once_with(1.5)
        assert result["abstained"] is True
        assert "503" in result["answer"]


# ---------------------------------------------------------------------------
# 6. Missing Documents & API / Evaluation Endpoints
# ---------------------------------------------------------------------------

class TestMissingDocumentsAndEvaluation:
    def test_missing_file_raises_file_not_found(self, tmp_path):
        """Loading a non-existent file raises FileNotFoundError cleanly."""
        from backend.core.ingestion import load_file_documents

        with pytest.raises(FileNotFoundError):
            load_file_documents(str(tmp_path / "missing.pdf"))

    def test_upload_unsupported_type(self):
        """Uploading an unsupported file type returns 400."""
        from backend.main import app

        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/upload",
            files={"file": ("image.png", b"fake png data", "image/png")},
        )
        assert resp.status_code == 400

    def test_query_empty_string(self):
        """Posting an empty query returns 400."""
        from backend.main import app

        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "   "})
        assert resp.status_code == 400

    def test_files_and_chunks_empty_when_no_docs(self, tmp_path):
        """GET /files and /chunks handle empty directories cleanly."""
        from backend import main
        from backend.core import ingestion

        empty_docs = tmp_path / "docs"
        empty_docs.mkdir()
        fake_store = MagicMock()
        fake_store.get.return_value = {"metadatas": [], "documents": []}

        with patch.object(main, "DOCS_DIR", str(empty_docs)), \
             patch.object(ingestion, "get_vectorstore", return_value=fake_store):
            client = TestClient(main.app, raise_server_exceptions=False)
            r_files = client.get("/files")
            r_chunks = client.get("/chunks")

        assert r_files.status_code == 200
        assert r_files.json()["files"] == []
        assert r_chunks.status_code == 200
        assert r_chunks.json()["chunks"] == []

    def test_evaluation_missing_documents_handled(self, tmp_path):
        """Evaluation returns a clean error dict when no corpus documents exist."""
        from backend.core import evaluation

        empty_corpus = tmp_path / "empty_docs"
        empty_corpus.mkdir()
        ds = tmp_path / "eval.json"
        ds.write_text(json.dumps([{"question": "Q?", "answerable": True}]), encoding="utf-8")

        with patch.object(evaluation, "SAMPLE_DOCS_DIR", str(empty_corpus)), \
             patch.object(evaluation, "DOCS_DIR", str(empty_corpus)):
            res = evaluation.run_evaluation(llm=_make_mock_llm("{}"), dataset_path=str(ds))

        assert "error" in res

    def test_evaluation_benchmarks_two_configs_with_mock_llm(self, tmp_path):
        """Evaluation runs both 350-char and 900-char configs and computes metrics."""
        from backend.core import evaluation

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "sample.md").write_text(
            "# Methodology\n\nUses all-MiniLM-L6-v2 and ChatGoogleGenerativeAI.\n"
            + ("Extra detail sentence. " * 30),
            encoding="utf-8",
        )
        ds = tmp_path / "eval.json"
        ds.write_text(
            json.dumps([
                {
                    "id": "q1",
                    "question": "Which model?",
                    "answerable": True,
                    "expected_source": "sample.md",
                    "expected_keywords": ["all-MiniLM-L6-v2"],
                    "expected_chunk_ids": [],
                },
                {
                    "id": "q2",
                    "question": "Atlantis capital?",
                    "answerable": False,
                    "expected_source": None,
                    "expected_keywords": [],
                    "expected_chunk_ids": [],
                },
            ]),
            encoding="utf-8",
        )

        # Mock LLM cites the first retrieved chunk_id for q1 and abstains for q2
        import re as _re

        def fake_invoke(messages):
            prompt = messages[1].content
            if "Atlantis" in prompt:
                return AIMessage(content=json.dumps({
                    "answer": "Insufficient information.",
                    "abstained": True,
                    "citations": [],
                }))
            match = _re.search(r"\[chunk_id=([^\]]+)\]", prompt)
            cid = match.group(1) if match else "sample.md::chunk_0"
            return AIMessage(content=json.dumps({
                "answer": "It uses all-MiniLM-L6-v2.",
                "abstained": False,
                "citations": [{"chunk_id": cid, "snippet": "Extra detail"}],
            }))

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = fake_invoke

        with patch("backend.core.evaluation._get_embeddings", return_value=FakeEmbeddings(size=384)):
            res = evaluation.run_evaluation(
                llm=mock_llm,
                dataset_path=str(ds),
                corpus_dir=str(corpus),
            )

        assert "configs" in res
        assert len(res["configs"]) == 2
        cfg_a, cfg_b = res["configs"]
        assert cfg_a["chunk_size"] == 350
        assert cfg_b["chunk_size"] == 900
        assert cfg_a["num_chunks"] >= cfg_b["num_chunks"]
        assert cfg_a["abstention_accuracy"] == 1.0
        assert cfg_a["recall_at_3"] is not None
        assert len(cfg_a["per_question"]) == 2
        assert "retrieved_passages" in cfg_a["per_question"][0]
