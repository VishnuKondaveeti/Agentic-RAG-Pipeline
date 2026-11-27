"""
Evaluation engine: benchmarks two distinct chunking/retrieval configurations
(350-char chunks vs 900-char chunks, k=3) on data/eval_dataset.json and reports
Recall@3, Citation Validity, Abstention Accuracy, and Average Latency, plus
per-question outputs.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from .agent import AgenticRAG, _get_llm
from .ingestion import (
    ALLOWED_EXTENSIONS,
    DOCS_DIR,
    _get_embeddings,
    load_file_documents,
    split_documents_with_metadata,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
EVAL_DATASET = os.path.join(DATA_DIR, "eval_dataset.json")
SAMPLE_DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")

EVAL_CONFIGS = [
    {"name": "350-char chunks (k=3)", "chunk_size": 350, "chunk_overlap": 70, "k": 3},
    {"name": "900-char chunks (k=3)", "chunk_size": 900, "chunk_overlap": 150, "k": 3},
]


def _load_corpus_documents(corpus_dir: Optional[str] = None) -> tuple[List[Document], List[str]]:
    """Load documents from sample_docs/ (falling back to DOCS_DIR if empty)."""
    search_dirs = [corpus_dir] if corpus_dir else [SAMPLE_DOCS_DIR, DOCS_DIR]

    for directory in search_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        docs: List[Document] = []
        files: List[str] = []
        for fname in sorted(os.listdir(directory)):
            if os.path.splitext(fname)[1].lower() in ALLOWED_EXTENSIONS:
                loaded = load_file_documents(os.path.join(directory, fname))
                if loaded:
                    docs.extend(loaded)
                    files.append(fname)
        if docs:
            return docs, files
    return [], []


def _build_ephemeral_retriever(
    client: chromadb.ClientAPI,
    collection_name: str,
    raw_docs: List[Document],
    chunk_size: int,
    chunk_overlap: int,
    k: int,
):
    """Chunk *raw_docs* with (chunk_size, chunk_overlap) into an isolated Chroma index."""
    # Group by source so chunk_id numbering starts at 0 per file
    by_source: Dict[str, List[Document]] = {}
    for doc in raw_docs:
        src = doc.metadata.get("source", "unknown")
        by_source.setdefault(src, []).append(doc)

    all_splits: List[Document] = []
    for src, src_docs in by_source.items():
        all_splits.extend(
            split_documents_with_metadata(
                src_docs,
                source_name=src,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=_get_embeddings(),
    )
    if all_splits:
        ids = [d.metadata["chunk_id"] for d in all_splits]
        store.add_documents(all_splits, ids=ids)

    return store.as_retriever(search_kwargs={"k": k}), len(all_splits)


def _compute_question_recall(
    q: Dict[str, Any], retrieved_passages: List[Dict[str, Any]]
) -> Optional[float]:
    """Compute Recall@k for an answerable question using chunk IDs or ground-truth keywords."""
    if not q.get("answerable", True):
        return None

    retrieved_ids = {p["chunk_id"] for p in retrieved_passages}
    expected_chunks = set(q.get("expected_chunk_ids") or [])
    if expected_chunks:
        return round(len(expected_chunks & retrieved_ids) / len(expected_chunks), 4)

    expected_keywords = [kw.lower() for kw in (q.get("expected_keywords") or []) if kw]
    if not expected_keywords:
        return None

    expected_source = q.get("expected_source")
    scoped_text = "\n".join(
        p["text"].lower()
        for p in retrieved_passages
        if not expected_source or p.get("source") == expected_source
    )
    hits = sum(1 for kw in expected_keywords if kw in scoped_text)
    return round(hits / len(expected_keywords), 4)


def _run_config(
    config: Dict[str, Any],
    questions: List[Dict[str, Any]],
    raw_docs: List[Document],
    llm,
    client: chromadb.ClientAPI,
) -> Dict[str, Any]:
    """Index corpus under *config*, evaluate all questions, and compute metrics."""
    col_name = f"eval_{config['chunk_size']}_{uuid.uuid4().hex[:8]}"
    try:
        retriever, num_chunks = _build_ephemeral_retriever(
            client=client,
            collection_name=col_name,
            raw_docs=raw_docs,
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            k=config["k"],
        )

        agent = AgenticRAG(llm=llm, retriever=retriever, k=config["k"])

        per_question: List[Dict[str, Any]] = []
        total_latency = 0.0
        recall_scores: List[float] = []
        citation_valid = 0
        citation_total = 0
        abstain_correct = 0

        for q in questions:
            query = q["question"]
            expected_answerable = bool(q.get("answerable", True))

            result = agent.run(query)
            latency = result["latency_ms"]
            total_latency += latency

            retrieved_passages = result["retrieved_passages"]
            retrieved_ids = {p["chunk_id"] for p in retrieved_passages}

            # Recall@3
            q_recall = _compute_question_recall(q, retrieved_passages)
            if q_recall is not None:
                recall_scores.append(q_recall)

            # Citation validity
            for c in result["citations"]:
                citation_total += 1
                if c.get("chunk_id") in retrieved_ids:
                    citation_valid += 1

            # Abstention accuracy
            is_abstain_correct = (expected_answerable and not result["abstained"]) or (
                not expected_answerable and result["abstained"]
            )
            if is_abstain_correct:
                abstain_correct += 1

            per_question.append(
                {
                    "id": q.get("id", ""),
                    "question": query,
                    "expected_source": q.get("expected_source"),
                    "expected_answerable": expected_answerable,
                    "abstained": result["abstained"],
                    "abstention_correct": is_abstain_correct,
                    "recall_at_3": q_recall,
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "retrieved_ids": [p["chunk_id"] for p in retrieved_passages],
                    "retrieved_passages": retrieved_passages,
                    "latency_ms": latency,
                }
            )

        n = len(questions) or 1
        recall_avg = (
            round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else None
        )
        return {
            "config": config["name"],
            "chunk_size": config["chunk_size"],
            "chunk_overlap": config["chunk_overlap"],
            "k": config["k"],
            "num_chunks": num_chunks,
            "num_questions": len(questions),
            "recall_at_3": recall_avg,
            "recall_at_k": recall_avg,
            "citation_validity": (
                round(citation_valid / citation_total, 4) if citation_total else 1.0
            ),
            "abstention_accuracy": round(abstain_correct / n, 4),
            "average_latency_ms": round(total_latency / n, 1),
            "per_question": per_question,
        }
    finally:
        try:
            client.delete_collection(col_name)
        except Exception:
            pass


def run_evaluation(
    llm=None,
    dataset_path: str = EVAL_DATASET,
    corpus_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full evaluation comparing 350-char vs 900-char chunk configs (k=3)."""
    if not os.path.isfile(dataset_path):
        return {"error": f"Eval dataset not found at {dataset_path}"}

    with open(dataset_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if not questions:
        return {"error": "Evaluation dataset is empty."}

    raw_docs, corpus_files = _load_corpus_documents(corpus_dir=corpus_dir)
    if not raw_docs:
        return {"error": "No documents found in sample_docs/ or data/documents/ to evaluate."}

    llm = llm or _get_llm()
    client = chromadb.EphemeralClient()

    results = [
        _run_config(cfg, questions=questions, raw_docs=raw_docs, llm=llm, client=client)
        for cfg in EVAL_CONFIGS
    ]
    return {"corpus_files": corpus_files, "configs": results}
