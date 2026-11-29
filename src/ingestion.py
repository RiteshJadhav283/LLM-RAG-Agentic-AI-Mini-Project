"""
Section-aware multi-format ingestion pipeline for Case Study 86.
Parses the 79-page By-Laws PDF, 25 Circular PDFs, and 4-sheet Excel Workbook
into a persistent ChromaDB collection with deterministic chunk IDs and rich metadata.
"""

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import openpyxl
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import settings

SECTION_PATTERN = re.compile(
    r"^(Section\s+\d+(?:\.\d+)*\s*:.*|CHAPTER\s+[IVXLC]+\s*:.*|SCHEDULE\s+[A-E]\s*:.*|ANNEXURE\s+[IVXLC]+\s*:.*)$",
    re.IGNORECASE,
)


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def make_chunk_id(doc_id: str, page: int, sheet_name: str, chunk_idx: int, text: str) -> str:
    """Create a deterministic chunk ID so re-running ingestion updates rather than duplicates."""
    raw = f"{doc_id}|{page}|{sheet_name}|{chunk_idx}|{text[:120]}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    loc = f"s_{sheet_name}" if sheet_name else f"p{page}"
    return f"{doc_id}__{loc}__c{chunk_idx}__{digest}"


def split_text_overlapping(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text along sentence/newline boundaries with controlled character overlap."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at newline, then period+space, then space
            nl_pos = cleaned.rfind("\n", start + int(chunk_size * 0.5), end)
            period_pos = cleaned.rfind(". ", start + int(chunk_size * 0.5), end)
            space_pos = cleaned.rfind(" ", start + int(chunk_size * 0.5), end)
            if nl_pos != -1:
                end = nl_pos + 1
            elif period_pos != -1:
                end = period_pos + 2
            elif space_pos != -1:
                end = space_pos + 1

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_sections_on_page(page_text: str, current_section: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Walk lines on a PDF page, grouping text under its exact Section/Chapter heading.
    Returns (last_active_section, list of (section_heading, section_body)).
    """
    lines = page_text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    active_sec = current_section
    buf: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Match explicit Section/Chapter/Schedule/Annexure headings
        if SECTION_PATTERN.match(stripped):
            if buf:
                blocks.append((active_sec, buf))
                buf = []
            # Normalize short key e.g. "Section 5.1" if available, keep full heading in text
            active_sec = stripped.split(":")[0].strip()
            buf.append(stripped)
        else:
            buf.append(stripped)

    if buf:
        blocks.append((active_sec, buf))

    return active_sec, [(sec, "\n".join(b_lines)) for sec, b_lines in blocks]


def parse_pdf_document(doc_meta: dict[str, Any], chunk_size: int, overlap: int) -> list[ChunkRecord]:
    """Parse a PDF document page-by-page into section-aware ChunkRecords."""
    filepath = Path(doc_meta["filepath"])
    reader = PdfReader(filepath)
    records: list[ChunkRecord] = []

    doc_id = doc_meta["doc_id"]
    current_section = doc_meta.get("title", doc_id)

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue

        is_directory = "Society Code: VDCS-" in raw_text

        current_section, section_blocks = extract_sections_on_page(raw_text, current_section)

        chunk_counter = 0
        for sec_key, sec_text in section_blocks:
            sub_chunks = split_text_overlapping(sec_text, chunk_size=chunk_size, overlap=overlap)
            for sub in sub_chunks:
                # Ensure section context is visible in the chunk text if split mid-section
                enriched_text = sub if sub.startswith(sec_key) else f"[{sec_key}] {sub}"
                cid = make_chunk_id(doc_id, page_num, "", chunk_counter, enriched_text)
                records.append(
                    ChunkRecord(
                        chunk_id=cid,
                        text=enriched_text,
                        metadata={
                            "doc_id": doc_id,
                            "title": doc_meta["title"],
                            "doc_type": doc_meta["doc_type"],
                            "section": sec_key,
                            "page": page_num,
                            "sheet_name": "",
                            "version_year": int(doc_meta.get("version_year", 2022)),
                            "is_active": bool(doc_meta.get("is_active", True)),
                            "supersedes": str(doc_meta.get("supersedes") or ""),
                            "superseded_by": str(doc_meta.get("superseded_by") or ""),
                            "is_directory_card": bool(is_directory),
                        },
                    )
                )
                chunk_counter += 1

    return records


def parse_workbook_document(doc_meta: dict[str, Any]) -> list[ChunkRecord]:
    """Parse the 4-sheet Excel Payment-Schedule Workbook into structured ChunkRecords."""
    filepath = Path(doc_meta["filepath"])
    wb = openpyxl.load_workbook(filepath, data_only=True)
    records: list[ChunkRecord] = []
    doc_id = doc_meta["doc_id"]

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue

        # Locate the header row (first row with >= 4 non-empty cells)
        header_idx = 0
        for idx, r in enumerate(rows):
            non_empty = [c for c in r if c is not None and str(c).strip() != ""]
            if len(non_empty) >= 4:
                header_idx = idx
                break

        headers = [str(c).strip() if c is not None else f"Col_{i}" for i, c in enumerate(rows[header_idx])]
        data_rows = rows[header_idx + 1 :]

        is_hist_sheet = "Historical" in sheet_name or "2023" in sheet_name
        is_dir_sheet = "140_Societies" in sheet_name
        version_year = 2023 if is_hist_sheet else 2024
        is_active = not is_hist_sheet

        # Group directory rows in batches of 8 to avoid creating 140 tiny chunks
        batch_size = 8 if is_dir_sheet else 4
        chunk_idx = 0
        for start in range(0, len(data_rows), batch_size):
            batch = data_rows[start : start + batch_size]
            lines = [f"Workbook Sheet: {sheet_name}"]
            for r in batch:
                pairs = [
                    f"{headers[i]}: {str(val).strip()}"
                    for i, val in enumerate(r)
                    if i < len(headers) and val is not None and str(val).strip() != ""
                ]
                if pairs:
                    lines.append(" | ".join(pairs))

            if len(lines) <= 1:
                continue

            chunk_text = "\n".join(lines)
            cid = make_chunk_id(doc_id, 1, sheet_name, chunk_idx, chunk_text)
            records.append(
                ChunkRecord(
                    chunk_id=cid,
                    text=chunk_text,
                    metadata={
                        "doc_id": doc_id,
                        "title": doc_meta["title"],
                        "doc_type": "workbook",
                        "section": f"Sheet: {sheet_name}",
                        "page": 1,
                        "sheet_name": sheet_name,
                        "version_year": version_year,
                        "is_active": is_active,
                        "supersedes": "Historical_FY2023_24_Schedule" if sheet_name == "FY2024_25_Payment_Schedule" else "",
                        "superseded_by": "FY2024_25_Payment_Schedule" if is_hist_sheet else "",
                        "is_directory_card": bool(is_dir_sheet),
                    },
                )
            )
            chunk_idx += 1

    return records


def run_ingestion(reset: bool = False) -> dict[str, Any]:
    """Run full ingestion of all manifest documents into persistent ChromaDB."""
    t0 = time.perf_counter()
    with open(settings.manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_chunks: list[ChunkRecord] = []
    doc_counts = {"pdf": 0, "workbook": 0}

    for doc_meta in manifest["documents"]:
        fmt = doc_meta.get("format", "pdf")
        if fmt == "pdf":
            all_chunks.extend(
                parse_pdf_document(doc_meta, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
            )
            doc_counts["pdf"] += 1
        elif fmt == "xlsx":
            all_chunks.extend(parse_workbook_document(doc_meta))
            doc_counts["workbook"] += 1

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    if reset:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    embedder = SentenceTransformer(settings.embedding_model)
    batch_size = 64
    for start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c.metadata for c in batch],
        )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "documents_processed": doc_counts["pdf"] + doc_counts["workbook"],
        "pdfs_processed": doc_counts["pdf"],
        "workbooks_processed": doc_counts["workbook"],
        "chunks_upserted": len(all_chunks),
        "collection_total_count": collection.count(),
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Redhill Dairy Federation corpus into ChromaDB.")
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild the ChromaDB collection.")
    args = parser.parse_args()
    summary = run_ingestion(reset=args.reset)
    print(json.dumps(summary, indent=2))

