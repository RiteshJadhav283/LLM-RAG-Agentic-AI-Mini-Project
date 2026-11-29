"""
End-to-end Grounded RAG Pipeline Orchestrator for Case Study 86.
Combines temporal retrieval, similarity confidence gate, local Ollama generation,
and programmatic citation verification.
"""

import time
from dataclasses import dataclass

from src.config import settings
from src.llm_engine import OllamaClient
from src.retriever import RetrievedChunk, VectorRetriever
from src.verifier import (
    STANDARD_REFUSAL,
    Citation,
    build_grounded_prompts,
    verify_response,
)


@dataclass
class RAGResult:
    query: str
    answer: str
    is_refusal: bool
    refusal_reason: str | None
    temporal_intent: str
    citations: list[Citation]
    citation_valid: bool
    verification_warning: str | None
    retrieved_chunks: list[RetrievedChunk]
    max_similarity: float
    model_used: str
    total_latency_ms: float = 0.0


class RedhillRAGPipeline:
    """Main RAG pipeline coordinating retrieval, confidence gate, local LLM generation, and verification."""

    def __init__(
        self,
        retriever: VectorRetriever | None = None,
        llm_client: OllamaClient | None = None,
    ):
        self.retriever = retriever or VectorRetriever()
        self.llm_client = llm_client or OllamaClient()

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> RAGResult:
        t0 = time.perf_counter()
        threshold = settings.min_similarity_threshold if similarity_threshold is None else similarity_threshold

        retrieval = self.retriever.retrieve(query, top_k=top_k)

        # Layer 1 Guardrail: Pre-generation Retrieval Confidence Gate
        if not retrieval.chunks or retrieval.max_similarity < threshold:
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return RAGResult(
                query=query,
                answer=STANDARD_REFUSAL,
                is_refusal=True,
                refusal_reason="low_retrieval_similarity",
                temporal_intent=retrieval.intent,
                citations=[],
                citation_valid=True,
                verification_warning=None,
                retrieved_chunks=retrieval.chunks,
                max_similarity=retrieval.max_similarity,
                model_used="confidence_gate",
                total_latency_ms=elapsed,
            )

        # Layer 2: Grounded Generation via Local Ollama
        sys_prompt, usr_prompt = build_grounded_prompts(query, retrieval.chunks)
        llm_resp = self.llm_client.generate(sys_prompt, usr_prompt)

        # Layer 3: Programmatic Citation & Refusal Verification
        verification = verify_response(llm_resp.text, retrieval.chunks)

        # Single self-correction retry if model forgot citations or cited an out-of-range index
        if not verification.citation_valid and not verification.is_refusal:
            retry_prompt = (
                usr_prompt
                + f"\n\nCORRECTION REQUIRED: Your previous answer had an issue ({verification.warning}). "
                f"Only cite valid numbers from 1 to {len(retrieval.chunks)} using [SOURCE X], "
                "or reply starting with 'NOT IN DOCUMENTS:'."
            )
            llm_resp = self.llm_client.generate(sys_prompt, retry_prompt)
            verification = verify_response(llm_resp.text, retrieval.chunks)

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return RAGResult(
            query=query,
            answer=verification.answer_text,
            is_refusal=verification.is_refusal,
            refusal_reason="llm_grounded_refusal" if verification.is_refusal else None,
            temporal_intent=retrieval.intent,
            citations=verification.citations,
            citation_valid=verification.citation_valid,
            verification_warning=verification.warning,
            retrieved_chunks=retrieval.chunks,
            max_similarity=retrieval.max_similarity,
            model_used=llm_resp.model,
            total_latency_ms=elapsed,
        )
