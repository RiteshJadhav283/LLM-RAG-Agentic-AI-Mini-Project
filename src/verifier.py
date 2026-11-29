"""
Grounded prompt builder and programmatic citation/refusal verifier for Case Study 86.
Ensures every [SOURCE X] tag in the LLM response maps to a real retrieved chunk.
"""

import re
from dataclasses import dataclass, field

from src.retriever import RetrievedChunk

STANDARD_REFUSAL = (
    "NOT IN DOCUMENTS: This information is not covered in the available Redhill Federation "
    "by-laws, circulars, or payment schedules. Please contact the Redhill head office."
)

SOURCE_GROUP_PATTERN = re.compile(r"\[([^\]]*SOURCE[^\]]*)\]", re.IGNORECASE)
SOURCE_NUM_PATTERN = re.compile(r"SOURCE\s*(\d+)", re.IGNORECASE)

REFUSAL_PHRASES = (
    "not in documents",
    "not covered in the available",
    "not covered in the provided",
    "do not contain information",
    "does not contain information",
    "not mentioned in the provided",
    "cannot answer from the provided",
    "no information in the provided",
)


@dataclass
class Citation:
    source_num: int
    doc_id: str
    title: str
    section: str
    page: int
    sheet_name: str
    is_active: bool
    snippet: str


@dataclass
class VerificationResult:
    answer_text: str
    is_refusal: bool
    cited_indices: list[int]
    invalid_indices: list[int]
    citations: list[Citation] = field(default_factory=list)
    citation_valid: bool = True
    warning: str | None = None


def build_grounded_prompts(query: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """Construct strict grounding system and user prompts with numbered source blocks."""
    system_prompt = (
        "You are the official Rules & Operations Assistant for Redhill Cooperative Dairy Federation Ltd.\n"
        "Follow these NON-NEGOTIABLE rules:\n"
        "1. Answer ONLY using facts explicitly stated in the numbered [SOURCE X] passages below.\n"
        "2. Every factual statement in your answer MUST include an inline citation like [SOURCE 1] or [SOURCE 1, SOURCE 2].\n"
        "3. NEVER invent source numbers, page numbers, or external dairy policies.\n"
        "4. Pay close attention to whether a source is marked ACTIVE or SUPERSEDED / HISTORICAL. "
        "Note: Today is FY 2024-25 (2024). Therefore, 'last year' refers to FY 2023-24 (Circular 2023-08 / Historical FY 2023-24 Schedule). "
        "For current rules, rely on ACTIVE sources. For 'last year' or 2023 questions, answer directly from the FY 2023-24 / Circular 2023-08 sources.\n"
        "5. If the topic is completely absent from the provided sources, refuse politely by starting with exactly: 'NOT IN DOCUMENTS:'.\n"
        "6. IMPORTANT: Do NOT use 'NOT IN DOCUMENTS:' when the sources explicitly answer 'No', 'discontinued', 'revoked', or 'superseded' "
        "(for example, if asked whether cash payment or an old circular is still valid and the source says it is discontinued/superseded, answer 'No' and cite the source)."
    )

    source_blocks = []
    for c in chunks:
        meta = c.metadata
        status = "CURRENT / ACTIVE" if meta.get("is_active", True) else "SUPERSEDED / HISTORICAL"
        loc = f"Sheet: {meta['sheet_name']}" if meta.get("sheet_name") else f"Page {meta.get('page', 1)}"
        block = (
            f"[SOURCE {c.source_num}]\n"
            f"Document: {meta.get('doc_id')} ({meta.get('title')})\n"
            f"Status: {status} (Year: {meta.get('version_year')})\n"
            f"Location: {meta.get('section')} | {loc}\n"
            f"Content:\n{c.text}"
        )
        source_blocks.append(block)

    user_prompt = (
        "RETRIEVED FEDERATION DOCUMENTS:\n"
        "========================================\n"
        + "\n\n---\n\n".join(source_blocks)
        + "\n========================================\n\n"
        f"SECRETARY QUESTION: {query}\n\n"
        "Provide a clear, accurate answer grounded strictly in the sources above with [SOURCE X] citations, "
        "or start with 'NOT IN DOCUMENTS:' if the answer is absent."
    )
    return system_prompt, user_prompt


def extract_source_indices(text: str) -> list[int]:
    """Extract unique cited source numbers in order of appearance from [SOURCE X] tags."""
    seen = set()
    indices: list[int] = []
    for group in SOURCE_GROUP_PATTERN.findall(text):
        for num_str in SOURCE_NUM_PATTERN.findall(group):
            num = int(num_str)
            if num not in seen:
                seen.add(num)
                indices.append(num)
    return indices


def verify_response(raw_text: str, chunks: list[RetrievedChunk]) -> VerificationResult:
    """Validate that all cited [SOURCE X] tags exist in retrieved chunks and check refusal state."""
    cleaned = raw_text.strip()
    lower = cleaned.lower()
    is_refusal = any(phrase in lower for phrase in REFUSAL_PHRASES)

    chunk_map = {c.source_num: c for c in chunks}
    cited_indices = extract_source_indices(cleaned)
    invalid_indices = [idx for idx in cited_indices if idx not in chunk_map]

    citations: list[Citation] = []
    for idx in cited_indices:
        if idx in chunk_map:
            c = chunk_map[idx]
            meta = c.metadata
            citations.append(
                Citation(
                    source_num=c.source_num,
                    doc_id=str(meta.get("doc_id", "")),
                    title=str(meta.get("title", "")),
                    section=str(meta.get("section", "")),
                    page=int(meta.get("page", 1)),
                    sheet_name=str(meta.get("sheet_name", "")),
                    is_active=bool(meta.get("is_active", True)),
                    snippet=c.text[:220].replace("\n", " ") + ("..." if len(c.text) > 220 else ""),
                )
            )

    warning = None
    citation_valid = True

    if invalid_indices:
        citation_valid = False
        warning = f"Fabricated citation index detected: {invalid_indices} not in retrieved sources 1..{len(chunks)}."
    elif not is_refusal and not cited_indices:
        citation_valid = False
        warning = "Model answered without citing any [SOURCE X] tag."

    return VerificationResult(
        answer_text=cleaned,
        is_refusal=is_refusal,
        cited_indices=cited_indices,
        invalid_indices=invalid_indices,
        citations=citations,
        citation_valid=citation_valid,
        warning=warning,
    )
