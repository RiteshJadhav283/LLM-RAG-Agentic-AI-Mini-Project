"""
FastAPI backend server for Case Study 86: Redhill Cooperative Dairy Federation.
100% local stack: ChromaDB + BAAI/bge-small-en-v1.5 + Local Ollama (llama3.2:3b).
"""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import settings
from src.rag_pipeline import RedhillRAGPipeline

_pipeline: RedhillRAGPipeline | None = None


def get_pipeline() -> RedhillRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RedhillRAGPipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Redhill Cooperative Dairy Federation — Grounded RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=settings.top_k, ge=1, le=10)
    similarity_threshold: float = Field(default=settings.min_similarity_threshold, ge=0.0, le=0.95)


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index_path = BASE_DIR / "web" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    pipeline = get_pipeline()
    ollama_online = pipeline.llm_client.health_check()
    chunk_count = pipeline.retriever._collection.count()

    manifest_summary = {"total_documents": 27, "bylaws_pages": 79, "total_circulars": 25}
    if settings.manifest_path.exists():
        manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        manifest_summary = {
            "total_documents": manifest.get("total_documents", 27),
            "bylaws_pages": manifest.get("bylaws_pages", 79),
            "total_circulars": manifest.get("total_circulars", 25),
        }

    return {
        "status": "ok",
        "ollama": {
            "online": ollama_online,
            "model": settings.ollama_model,
            "base_url": settings.ollama_base_url,
        },
        "corpus": {
            **manifest_summary,
            "total_chunks": chunk_count,
            "embedding_model": settings.embedding_model,
        },
        "defaults": {
            "top_k": settings.top_k,
            "min_similarity_threshold": settings.min_similarity_threshold,
            "temperature": settings.llm_temperature,
        },
    }


@app.get("/api/corpus")
async def get_corpus() -> dict[str, Any]:
    if not settings.manifest_path.exists():
        raise HTTPException(status_code=404, detail="corpus_manifest.json not found.")
    return json.loads(settings.manifest_path.read_text(encoding="utf-8"))


@app.get("/api/benchmark")
async def get_benchmark() -> dict[str, Any]:
    report_path = settings.eval_results_dir / "eval_report.json"
    if not report_path.exists():
        return {"available": False, "metrics": {}, "results": []}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    return {"available": True, **data}


@app.post("/api/query")
async def run_query(req: QueryRequest) -> dict[str, Any]:
    pipeline = get_pipeline()
    try:
        res = pipeline.answer(
            query=req.query.strip(),
            top_k=req.top_k,
            similarity_threshold=req.similarity_threshold,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "query": res.query,
        "answer": res.answer,
        "is_refusal": res.is_refusal,
        "refusal_reason": res.refusal_reason,
        "temporal_intent": res.temporal_intent,
        "citation_valid": res.citation_valid,
        "verification_warning": res.verification_warning,
        "max_similarity": res.max_similarity,
        "model_used": res.model_used,
        "total_latency_ms": res.total_latency_ms,
        "citations": [
            {
                "source_num": c.source_num,
                "doc_id": c.doc_id,
                "title": c.title,
                "section": c.section,
                "page": c.page,
                "sheet_name": c.sheet_name,
                "is_active": c.is_active,
                "snippet": c.snippet,
            }
            for c in res.citations
        ],
        "retrieved_chunks": [
            {
                "source_num": ch.source_num,
                "chunk_id": ch.chunk_id,
                "similarity": ch.similarity,
                "text": ch.text,
                "doc_id": ch.metadata.get("doc_id", ""),
                "title": ch.metadata.get("title", ""),
                "doc_type": ch.metadata.get("doc_type", ""),
                "section": ch.metadata.get("section", ""),
                "page": ch.metadata.get("page", 1),
                "sheet_name": ch.metadata.get("sheet_name", ""),
                "version_year": ch.metadata.get("version_year", 2024),
                "is_active": ch.metadata.get("is_active", True),
            }
            for ch in res.retrieved_chunks
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web.server:app", host="127.0.0.1", port=8000, reload=False)
