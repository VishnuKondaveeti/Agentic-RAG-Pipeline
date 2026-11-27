# Agentic RAG Overview

Retrieval-Augmented Generation (RAG) combines large language models with external
knowledge retrieval. An **agentic** RAG pipeline adds routing, self-reflection,
and tool-use on top of basic RAG.

## Key Components

1. **Document Ingestion** – Parse PDFs, Markdown, and plain-text files; split into
   overlapping chunks; store embeddings in a vector database (ChromaDB).
2. **Retriever** – Given a query, find the top-k most relevant chunks using
   cosine similarity over sentence-transformer embeddings.
3. **Grounded Generator** – An LLM that answers ONLY from retrieved evidence,
   citing specific chunk IDs, and abstaining when evidence is insufficient.
4. **Evaluation** – Measure Recall@k, Citation Validity, Abstention Accuracy,
   and latency across multiple retrieval configurations.

## Methodology

The pipeline uses the `all-MiniLM-L6-v2` sentence-transformer model for
embedding generation and Google Gemini (`ChatGoogleGenerativeAI`) for grounded
answer generation. Chunks are created with configurable size and overlap to
balance context and precision.
