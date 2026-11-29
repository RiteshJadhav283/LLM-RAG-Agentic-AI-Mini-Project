"""
Fast offline unit tests for Core RAG Engine components:
- Deterministic chunk IDs and overlapping text splitting
- Temporal intent classification
- Citation regex parsing, validation, and fabricated index rejection
- Local OllamaClient request & error handling
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.ingestion import make_chunk_id, split_text_overlapping
from src.llm_engine import OllamaClient, OllamaError
from src.retriever import RetrievedChunk, detect_temporal_intent, is_directory_query
from src.verifier import verify_response


def test_deterministic_chunk_id():
    id1 = make_chunk_id("01_Redhill_Federation_ByLaws_2022", 7, "", 0, "Milk fat is tested twice daily.")
    id2 = make_chunk_id("01_Redhill_Federation_ByLaws_2022", 7, "", 0, "Milk fat is tested twice daily.")
    id3 = make_chunk_id("01_Redhill_Federation_ByLaws_2022", 8, "", 0, "Milk fat is tested twice daily.")
    assert id1 == id2
    assert id1 != id3


def test_split_text_overlapping():
    sample = "Sentence one about milk testing. " * 30
    chunks = split_text_overlapping(sample, chunk_size=200, overlap=40)
    assert len(chunks) > 2
    assert all(len(c) <= 210 for c in chunks)


def test_temporal_intent_detection():
    assert detect_temporal_intent("When are payments made to members?") == "current"
    assert detect_temporal_intent("What was the payment day last year?") == "historical"
    assert detect_temporal_intent("In 2023, how much cash was allowed?") == "historical"
    assert detect_temporal_intent("Is Circular 2023-08 still valid today?") == "comparative"
    assert is_directory_query("Which block is VDCS-012 in?") is True
    assert is_directory_query("How often is milk fat tested?") is False


def test_verifier_valid_and_fabricated_citations():
    chunks = [
        RetrievedChunk(
            source_num=1,
            chunk_id="c1",
            text="Milk fat is tested twice daily.",
            similarity=0.82,
            metadata={"doc_id": "01_Redhill_Federation_ByLaws_2022", "title": "By-Laws", "section": "Section 5.1", "page": 7, "is_active": True},
        ),
        RetrievedChunk(
            source_num=2,
            chunk_id="c2",
            text="Payments are disbursed on the 3rd of every month.",
            similarity=0.78,
            metadata={"doc_id": "CIRC_2024_02", "title": "Circular 2024-02", "section": "Section 2.0", "page": 1, "is_active": True},
        ),
    ]

    ok = verify_response("Fat is tested twice daily [SOURCE 1]. Payments happen on the 3rd [SOURCE 2].", chunks)
    assert ok.citation_valid is True
    assert ok.cited_indices == [1, 2]
    assert ok.invalid_indices == []
    assert len(ok.citations) == 2

    bad = verify_response("Fat is tested daily [SOURCE 1, SOURCE 9].", chunks)
    assert bad.citation_valid is False
    assert bad.invalid_indices == [9]

    uncited = verify_response("Fat is tested twice daily.", chunks)
    assert uncited.citation_valid is False
    assert uncited.is_refusal is False

    refusal = verify_response("NOT IN DOCUMENTS: This is not covered in the federation documents.", chunks)
    assert refusal.is_refusal is True
    assert refusal.citation_valid is True


def test_ollama_client_success_and_error():
    client = OllamaClient(base_url="http://localhost:11434", model="llama3.2:3b", timeout=10)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"message": {"content": "Tested twice daily [SOURCE 1]."}}

    with patch("src.llm_engine.requests.post", return_value=mock_resp):
        res = client.generate("sys", "usr")
        assert res.model == "llama3.2:3b"
        assert "SOURCE 1" in res.text

    err_resp = MagicMock()
    err_resp.status_code = 500
    err_resp.text = "Internal Error"
    with patch("src.llm_engine.requests.post", return_value=err_resp):
        with pytest.raises(OllamaError):
            client.generate("sys", "usr")
