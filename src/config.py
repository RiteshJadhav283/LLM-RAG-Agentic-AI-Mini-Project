"""
Centralized configuration for Case Study 86: Redhill Cooperative Dairy Federation RAG Engine.
Uses 100% local embeddings (BAAI/bge-small-en-v1.5) and local Ollama LLM (llama3.2:3b).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # Project paths
    base_dir: Path = BASE_DIR
    docs_dir: Path = BASE_DIR / "data" / "documents"
    manifest_path: Path = BASE_DIR / "data" / "documents" / "corpus_manifest.json"
    chroma_dir: Path = BASE_DIR / "data" / "chromadb"
    collection_name: str = "redhill_dairy_corpus"
    eval_dataset_path: Path = BASE_DIR / "evaluation" / "test_dataset.json"
    eval_results_dir: Path = BASE_DIR / "evaluation" / "results"

    # Embedding & Chunking
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "750"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    # Retrieval & Confidence Gate
    top_k: int = int(os.getenv("TOP_K", "6"))
    min_similarity_threshold: float = float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.35"))

    # Local Ollama LLM
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "90"))

    # Generation Parameters
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "700"))


settings = Settings()
