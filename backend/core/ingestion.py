"""
Document ingestion: load PDF/MD/TXT files, split into overlapping chunks with
chunk_id, source, and page metadata, and store in ChromaDB.
"""

from functools import lru_cache
import os
import re
from typing import Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
DB_DIR = os.path.join(DATA_DIR, "db")
DOCS_DIR = os.path.join(DATA_DIR, "documents")
ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt"}

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached sentence-transformer embedding instance."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_file_documents(filepath: str) -> List[Document]:
    """Load a .pdf, .md, or .txt file into LangChain Document objects."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Document not found: {filepath}")

    basename = os.path.basename(filepath)
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        try:
            reader = PdfReader(filepath)
        except Exception as exc:
            raise ValueError(f"Unable to parse PDF '{basename}': {exc}") from exc

        docs: List[Document] = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": basename, "page": idx + 1},
                    )
                )
        return docs

    if ext in (".md", ".txt"):
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
        if not text:
            return []
        return [Document(page_content=text, metadata={"source": basename, "page": 1})]

    raise ValueError(f"Unsupported file extension '{ext}'. Allowed: .pdf, .md, .txt")


def split_documents_with_metadata(
    docs: List[Document],
    source_name: str,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> List[Document]:
    """Split documents into overlapping chunks with chunk_id, source, and page."""
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splits = splitter.split_documents(docs)

    for i, doc in enumerate(splits):
        doc.metadata["chunk_id"] = f"{source_name}::chunk_{i}"
        doc.metadata["source"] = source_name
        doc.metadata.setdefault("page", 1)

    return splits


def _format_chunk_records(splits: List[Document]) -> List[Dict]:
    """Convert chunk Documents into serializable metadata records."""
    records: List[Dict] = []
    for doc in splits:
        text = doc.page_content or ""
        records.append(
            {
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 1),
                "char_count": len(text),
                "preview": text[:160],
                "text": text,
            }
        )
    return records


def get_vectorstore() -> Chroma:
    """Return the persistent Chroma vector store."""
    return Chroma(persist_directory=DB_DIR, embedding_function=_get_embeddings())


def get_retriever(k: int = 3):
    """Return a top-k similarity retriever over the persistent Chroma store."""
    return get_vectorstore().as_retriever(search_kwargs={"k": k})


def ingest_file(
    filepath: str, chunk_size: int = 600, chunk_overlap: int = 120
) -> List[Dict]:
    """Load, chunk, deduplicate by source, and index a file into ChromaDB."""
    docs = load_file_documents(filepath)
    if not docs:
        return []

    basename = os.path.basename(filepath)
    splits = split_documents_with_metadata(
        docs,
        source_name=basename,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not splits:
        return []

    store = get_vectorstore()
    # Replace prior chunks for this source so re-uploading never duplicates
    try:
        existing = store.get(where={"source": basename}, include=[])
        if existing and existing.get("ids"):
            store.delete(ids=existing["ids"])
    except Exception:
        pass

    ids = [doc.metadata["chunk_id"] for doc in splits]
    store.add_documents(splits, ids=ids)
    return _format_chunk_records(splits)


def ingest_directory(
    directory: str = DOCS_DIR, chunk_size: int = 600, chunk_overlap: int = 120
) -> List[Dict]:
    """Ingest every supported file in *directory*."""
    if not os.path.isdir(directory):
        return []
    all_metas: List[Dict] = []
    for fname in sorted(os.listdir(directory)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in ALLOWED_EXTENSIONS:
            all_metas.extend(
                ingest_file(os.path.join(directory, fname), chunk_size, chunk_overlap)
            )
    return all_metas


def _chunk_sort_key(item: Dict):
    cid = item.get("chunk_id", "")
    match = re.search(r"::chunk_(\d+)$", cid)
    idx = int(match.group(1)) if match else 0
    return (item.get("source", ""), idx)


def list_chunks(source: Optional[str] = None) -> List[Dict]:
    """Return stored chunks from ChromaDB, optionally filtered by source."""
    store = get_vectorstore()
    try:
        kwargs = {"include": ["metadatas", "documents"]}
        if source:
            kwargs["where"] = {"source": source}
        result = store.get(**kwargs)
    except Exception:
        return []

    metadatas = result.get("metadatas") or []
    documents = result.get("documents") or []
    chunks: List[Dict] = []
    for meta, doc in zip(metadatas, documents):
        meta = meta or {}
        text = doc or ""
        chunks.append(
            {
                "chunk_id": meta.get("chunk_id", ""),
                "source": meta.get("source", ""),
                "page": meta.get("page", 1),
                "char_count": len(text),
                "preview": text[:160],
                "text": text,
            }
        )
    chunks.sort(key=_chunk_sort_key)
    return chunks


def delete_document(filename: str) -> bool:
    """Delete a document from DOCS_DIR and remove its chunks from ChromaDB."""
    safe_name = os.path.basename(filename)
    filepath = os.path.join(DOCS_DIR, safe_name)
    existed = False

    if os.path.isfile(filepath):
        os.remove(filepath)
        existed = True

    store = get_vectorstore()
    try:
        existing = store.get(where={"source": safe_name}, include=[])
        if existing and existing.get("ids"):
            store.delete(ids=existing["ids"])
            existed = True
    except Exception:
        pass

    return existed
