"""
FastAPI application – Agentic RAG Pipeline

Endpoints:
  POST   /upload            – upload .pdf/.md/.txt and ingest
  GET    /files             – list ingested files with chunk counts
  DELETE /files/{filename}  – delete an ingested file and its chunks
  GET    /chunks            – list stored chunks with metadata (?source=...)
  POST   /query             – grounded Q&A
  POST   /evaluate          – run evaluation benchmark
  /                         – serves frontend/index.html (static mount)
"""

from contextlib import asynccontextmanager
import os
import shutil
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.core.agent import AgenticRAG
from backend.core.evaluation import run_evaluation
from backend.core.ingestion import (
    ALLOWED_EXTENSIONS,
    DOCS_DIR,
    _get_embeddings,
    delete_document,
    ingest_file,
    list_chunks,
)

# Global agent – lazily initialized on startup or first request
agent: AgenticRAG | None = None


def _get_or_init_agent() -> AgenticRAG:
    global agent
    if agent is None:
        agent = AgenticRAG()
    return agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    try:
        await run_in_threadpool(_get_embeddings)
        agent = AgenticRAG()
        print("✓ Embeddings and AgenticRAG initialised")
    except Exception as e:
        print(f"⚠ AgenticRAG init deferred: {e}")
    yield


app = FastAPI(title="Agentic RAG Pipeline", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "")
    ext = os.path.splitext(safe_name)[1].lower()
    if not safe_name or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type. Upload .pdf, .md, or .txt.")

    os.makedirs(DOCS_DIR, exist_ok=True)
    filepath = os.path.join(DOCS_DIR, safe_name)
    existed_before = os.path.isfile(filepath)

    with open(filepath, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    try:
        chunks = await run_in_threadpool(ingest_file, filepath)
    except Exception as exc:
        if not existed_before and os.path.isfile(filepath):
            os.remove(filepath)
        raise HTTPException(400, f"Failed to ingest '{safe_name}': {exc}")

    if not chunks:
        if not existed_before and os.path.isfile(filepath):
            os.remove(filepath)
        raise HTTPException(
            400, f"No extractable text found in '{safe_name}'."
        )

    return {
        "filename": safe_name,
        "status": "uploaded_and_ingested",
        "chunks_created": len(chunks),
        "chunks": chunks,
    }


@app.get("/files")
def list_files():
    if not os.path.isdir(DOCS_DIR):
        return {"files": [], "file_details": []}
    files = sorted(
        f
        for f in os.listdir(DOCS_DIR)
        if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS
    )
    chunks = list_chunks()
    counts: dict[str, int] = {}
    for c in chunks:
        src = c.get("source", "")
        counts[src] = counts.get(src, 0) + 1

    return {
        "files": files,
        "file_details": [{"filename": f, "chunks": counts.get(f, 0)} for f in files],
    }


@app.delete("/files/{filename}")
def remove_file(filename: str):
    if not delete_document(filename):
        raise HTTPException(404, f"Document '{filename}' not found.")
    return {"filename": os.path.basename(filename), "status": "deleted"}


@app.get("/chunks")
def get_chunks(source: Optional[str] = None):
    return {"chunks": list_chunks(source=source)}


@app.post("/query")
async def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query must not be empty.")
    try:
        active_agent = _get_or_init_agent()
    except Exception as exc:
        raise HTTPException(503, f"Agent not ready – {exc}")
    return await run_in_threadpool(active_agent.run, req.query)


@app.post("/evaluate")
async def evaluate():
    try:
        active_agent = _get_or_init_agent()
    except Exception as exc:
        raise HTTPException(503, f"Agent not ready – {exc}")

    result = await run_in_threadpool(run_evaluation, active_agent.llm)
    if "error" in result:
        raise HTTPException(400, result["error"])
    return result


# ---- static mount (must be LAST) -----------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
