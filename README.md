# Redhill · Grounded RAG Assistant

**Ask a policy question. Inspect the evidence. Know when the documents do not answer it.**

A local-first document question-answering application built with **Python, ChromaDB, SentenceTransformers, Ollama, and FastAPI**. It searches a dairy federation's by-laws, circulars, and payment workbook, distinguishes current rules from superseded guidance, and returns answers with traceable source references.

Built for **Case Study 86: Redhill Cooperative Dairy Federation**. This is an academic portfolio project; the federation and its corpus are the case-study setting, not a claim of a production deployment.

[Quick start](#quick-start) · [Architecture](#architecture) · [Example questions](#example-questions) · [Evaluation](#evaluation) · [Implementation guide](#implementation-guide) · [Limitations](#limitations)

> **No hosted demo is required to explore the project.** Run the web interface locally, use the interactive CLI, or follow the source-code walkthrough below. Embeddings and answer generation run locally with the default configuration; initial model downloads require internet access.

## The problem

Secretaries across 140 village milk-collection societies need answers about testing, payments, failed samples, and loans. The information is spread across documents, and newer circulars can replace older policies. A plausible answer drawn from an obsolete circular can be just as unhelpful as an invented answer.

This project addresses three practical questions:

- **Where did the answer come from?** Preserve document, section, page, and worksheet metadata through retrieval and generation.
- **Which version applies?** Filter active and historical material according to the question.
- **What if the evidence is missing?** Gate low-similarity retrievals before generation and prompt the model to refuse unsupported questions.

## What is implemented

| Capability | Implementation |
| --- | --- |
| Multi-format ingestion | Text extraction from PDF pages and structured row groups from Excel worksheets |
| Section-aware chunking | Heading context, overlapping character windows, and deterministic chunk identifiers |
| Semantic search | Normalized SentenceTransformer embeddings stored in a persistent ChromaDB cosine index |
| Version-aware retrieval | Rule-based current, historical, and comparative query routing with metadata filters |
| Directory filtering | Excludes society-directory chunks from general policy queries |
| Local generation | Ollama chat requests with retrieved passages and explicit source labels |
| Retrieval gate | Returns a refusal before generation when no chunks meet the configured evidence threshold |
| Citation checks | Detects missing source tags and references outside the retrieved source set; retries generation once |
| Inspectable results | Answers include citations, retrieved passages, similarity scores, temporal intent, model, and latency |
| Multiple interfaces | Browser UI, JSON API, and interactive CLI |
| Evaluation harness | 30 labeled questions with retrieval, citation, refusal, and versioned-case checks |

### Included corpus

The [corpus manifest](data/documents/corpus_manifest.json) describes **27 documents**:

| Source | Size |
| --- | --- |
| Federation by-laws | 1 PDF, 79 pages |
| Operational circulars | 25 PDFs |
| Payment schedules | 1 Excel workbook, 4 worksheets |

The bundled by-laws contain 79 pages; the original case-study brief describes a 90-page source. The counts here describe the implemented corpus.

## Architecture

### Indexing the evidence

```mermaid
flowchart TD
    A["PDFs and Excel workbook"] --> B["Manifest and version metadata"]
    B --> C["PDF section extraction"]
    B --> D["Worksheet row grouping"]
    C --> E["Chunks with source locations"]
    D --> E
    E --> F["Local embedding model"]
    F --> G["Persistent ChromaDB index"]
```

### Answering a question

```mermaid
flowchart TD
    A["User question"] --> B["Temporal and directory classification"]
    B --> C["Embed query and filter vector search"]
    C --> D{"Evidence threshold met?"}
    D -->|No| E["Return refusal"]
    D -->|Yes| F["Ollama with numbered passages"]
    F --> G{"Citation references valid?"}
    G -->|Yes| H["Answer with source metadata"]
    G -->|No| I["One correction retry"]
    I --> J["Recheck and return result with any warning"]
```

**A valid reference is not proof of a true claim.** Citation validation checks that source numbers exist and that a non-refusal contains citations. It does not verify that every statement is supported by its cited passage. After one failed correction retry, an answer can still be returned with `citation_valid: false` and a warning.

## Example questions

These are demo prompts and expected behaviors from the [evaluation dataset](evaluation/test_dataset.json), **not recorded model outputs or guaranteed results**.

| Ask | What to inspect |
| --- | --- |
| “How often is milk fat tested at the collection centre?” | By-laws evidence for morning and evening testing; expected source: Section 5.1, page 7 |
| “When are payments made to members?” | Active payment policy from Circular 2024-02 rather than an obsolete schedule |
| “What was the payment day last year?” | Historical retrieval and the previous case-study year's payment schedule |
| “Is Circular 2023-08 still valid today?” | Comparative retrieval that can include active and superseded material |
| “Which block is VDCS-012 in?” | Directory-specific retrieval rather than general policy filtering |
| “What is the federation's policy on exporting milk powder?” | Refusal when the corpus does not provide the requested policy |

**Time is anchored to the case study:** the generation prompt treats “today” as FY 2024–25 and “last year” as FY 2023–24. It does not derive those phrases from the actual current date.

## Quick start

### 1. Prepare the environment

Use **Python 3.10 or newer**; the source uses modern union type syntax. Install [Ollama](https://ollama.com/) separately. Available memory and inference speed depend on the model and machine; this repository does not publish a hardware benchmark.

```bash
git clone https://github.com/RiteshJadhav283/LLM-RAG-Agentic-AI-Mini-Project.git
cd LLM-RAG-Agentic-AI-Mini-Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The dependency file is named **`requirement.txt`**, singular.

### 2. Start the local language model

```bash
ollama pull llama3.2:3b
ollama serve
```

If the Ollama desktop application already runs the server, do not start a second server. Leave it running while using the application.

### 3. Make corpus paths portable

The committed manifest contains absolute paths from the development machine. The current ingestion code reads `filepath` directly. From the repository root, regenerate those entries using the included relative paths:

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path.cwd()
manifest_path = root / "data/documents/corpus_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
for document in manifest["documents"]:
    path = root / "data/documents" / document["relative_path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    document["filepath"] = str(path.resolve())
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("Corpus paths updated for this checkout.")
PY
```

This changes only local manifest paths; avoid committing your machine-specific path changes.

### 4. Build the vector index

```bash
python -m src.ingestion
```

The first run downloads `BAAI/bge-small-en-v1.5` through SentenceTransformers, parses the corpus, and persists embeddings under `data/chromadb/`. Ingestion prints document and chunk counts.

Identical chunks are upserted using deterministic IDs. If documents, chunk settings, or the embedding model change, rebuild the collection:

```bash
python -m src.ingestion --reset
```

`--reset` deletes and rebuilds this project's ChromaDB collection. Ordinary upserts do not remove stale chunks left by deleted or changed documents.

### 5. Open the application

```bash
python -m web.server
```

Open **http://127.0.0.1:8000**. Interactive API documentation is available at **http://127.0.0.1:8000/docs**.

The web interface includes a question-answering workspace, corpus registry, and benchmark view. The benchmark view needs a generated evaluation report.

### Prefer the terminal?

```bash
python scripts/run_cli.py
```

Enter a question, inspect the answer and source references, and type `/quit` to exit.

For six predefined case-study questions:

```bash
python scripts/run_cli.py --smoke-test
```

This smoke runner prints results for inspection; it is not an assertion-based pass/fail suite.

## A five-minute local walkthrough

1. Ask the milk-fat testing question and inspect the citation's document, section, and page.
2. Ask when payments are made, then ask what the payment day was “last year.” Compare retrieved source versions.
3. Ask whether Circular 2023-08 is still valid to exercise comparative retrieval.
4. Ask about milk-powder exports and inspect the refusal behavior.
5. Open the corpus registry, then run the evaluation harness to populate the benchmark view.

This sequence demonstrates retrieval, version handling, source traceability, and refusal behavior without a hosted deployment.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Browser interface |
| `POST` | `/api/query` | Answer a question and return retrieval evidence |
| `GET` | `/api/status` | Model availability, corpus counts, and defaults |
| `GET` | `/api/corpus` | Corpus manifest |
| `GET` | `/api/benchmark` | Saved evaluation report, or `available: false` |

```bash
curl -X POST http://127.0.0.1:8000/api/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"When are payments made to members?","top_k":6,"similarity_threshold":0.35}'
```

The response includes `answer`, `is_refusal`, `refusal_reason`, `temporal_intent`, `citation_valid`, `verification_warning`, `citations`, `retrieved_chunks`, `max_similarity`, `model_used`, and `total_latency_ms`.

Each citation carries a document identifier, title, section, page or worksheet, active status, and a short evidence snippet. Retrieved chunks expose the passages and similarity scores used for generation.

## Configuration

Create an optional `.env` file in the repository root. Defaults are defined in [src/config.py](src/config.py).

| Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformer model |
| `CHUNK_SIZE` | `750` | PDF chunk window in characters, not tokens |
| `CHUNK_OVERLAP` | `120` | Character overlap between PDF chunks |
| `TOP_K` | `6` | Default number of retrieved passages |
| `MIN_SIMILARITY_THRESHOLD` | `0.35` | Minimum best-match similarity to proceed to generation |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Generation model |
| `OLLAMA_TIMEOUT_SEC` | `90` | HTTP request timeout |
| `LLM_TEMPERATURE` | `0.1` | Generation temperature |
| `MAX_TOKENS` | `700` | Maximum generated tokens |

The Ollama client requests a 4,096-token context window. Similarity is computed from cosine distance as `max(0, 1 - distance)`; it is **not a calibrated probability of correctness**. Keep overlap smaller than chunk size, and rebuild the index when changing the embedding model or chunking configuration.

## Evaluation

### Component tests

```bash
python -m pytest tests/test_core_rag.py -q
```

The five test functions cover deterministic chunk IDs, text splitting, temporal classification, citation parsing and invalid-index detection, and mocked Ollama success/error responses. They do not require a running Ollama server, but the Python dependencies must be installed.

### End-to-end evaluation

Requires the ingested corpus and running Ollama model:

```bash
python evaluation/run_evaluation.py
```

For a short trial:

```bash
python evaluation/run_evaluation.py --limit 6
```

Both commands write the same report paths; a limited run replaces any previous full report.

| Output | Contents |
| --- | --- |
| `evaluation/results/eval_report.json` | Aggregate metrics and per-question results |
| `evaluation/results/eval_sheet.csv` | Questions, answers, expected/actual citations, and failure reasons |

The harness measures retrieval hit rate, citation validity, expected-source match rate, refusal rate on unanswerable questions, pass rate on versioned cases, and latency. For answerable questions, source matching succeeds when at least one expected **document/page** pair is found; it does not compare sections or worksheet names. Refusals may count as citation-valid without containing citations.

**These are structural and source-selection checks, not a semantic answer-accuracy score.** Although the dataset contains reference answers, the evaluator does not compare generated answer meaning against them. Generated reports are ignored by Git, and no benchmark percentages are claimed here without an accompanying measured report and execution environment.

## Implementation guide

| File | What to look for |
| --- | --- |
| [src/ingestion.py](src/ingestion.py) | PDF section extraction, workbook row grouping, metadata, embeddings, and ChromaDB upserts |
| [src/retriever.py](src/retriever.py) | Temporal routing, directory filtering, cosine search, and historical fallback |
| [src/rag_pipeline.py](src/rag_pipeline.py) | Retrieval gate, generation, citation check, one retry, and result assembly |
| [src/verifier.py](src/verifier.py) | Source-grounded prompts, citation parsing, and refusal detection |
| [src/llm_engine.py](src/llm_engine.py) | Ollama health checks, chat requests, timeouts, and errors |
| [src/config.py](src/config.py) | Environment-based defaults |
| [web/server.py](web/server.py) | FastAPI endpoints and response schema |
| [web/index.html](web/index.html) | Question workspace, corpus registry, and benchmark interface |
| [scripts/run_cli.py](scripts/run_cli.py) | Interactive CLI and six-question smoke walkthrough |
| [evaluation/run_evaluation.py](evaluation/run_evaluation.py) | Metric calculations and JSON/CSV export |
| [tests/test_core_rag.py](tests/test_core_rag.py) | Component tests with mocked model responses |

For a quick code review, start with `rag_pipeline.py`, then follow `retriever.py` and `verifier.py` to see how evidence is selected and checked.

## Design decisions

- **Local inference:** supports a demo without a hosted LLM API key. Model downloads are required initially, and performance depends on local hardware.
- **Explicit source metadata:** makes retrieved evidence inspectable instead of returning only an answer string.
- **Version filtering before generation:** limits current-policy questions to active material. Historical queries can fall back to active sources when historical evidence is missing or weak.
- **Rule-based temporal routing:** keeps behavior easy to inspect, with limited coverage of arbitrary date expressions.
- **One correction retry:** gives the model a chance to repair missing or invalid citation references without an unbounded generation loop.

## Limitations

- This is a **RAG pipeline with deterministic orchestration**, not an autonomous agent that plans and invokes arbitrary tools.
- Citation checks validate references, not factual entailment or citation coverage for every claim. Hallucinations remain possible.
- Version status comes from curated metadata and fixed case-study rules. It is not inferred automatically from legal text or live dates.
- PDF parsing uses text extraction, without OCR for scanned pages. Workbook handling assumes the supplied sheet structure and names.
- The web UI loads Tailwind and fonts from external services. Local inference does not mean the entire browser experience works offline.
- The local API has no authentication or rate limiting and returns corpus metadata. A public deployment would require additional engineering.
- Dependencies use minimum versions rather than a locked environment. Reproducibility across future package versions is not guaranteed.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| PDF/workbook path not found | Run the manifest-path preparation step from the repository root |
| ChromaDB collection missing at startup | Run `python -m src.ingestion` before starting the server or CLI |
| Ollama offline or connection refused | Start Ollama and check that port 11434 is available |
| Model unavailable | Run `ollama pull llama3.2:3b`, or pull the model named in your `.env` |
| First run is slow | Allow time for embedding/model downloads and index creation |
| Generation times out | Check local resource use; adjust `OLLAMA_TIMEOUT_SEC` if appropriate |
| Benchmark view is empty | Run `python evaluation/run_evaluation.py` |
| Old results after corpus changes | Rebuild the collection with `python -m src.ingestion --reset` |
| Correct-looking answer has a citation warning | Inspect `verification_warning` and retrieved passages; a retry does not guarantee repair |

## Future improvements

Potential next steps, **not implemented features**: resolve manifest paths automatically; add claim-level grounding evaluation; support broader date interpretation; bundle frontend assets for offline use; introduce dependency locking and CI; and publish a reproducible evaluation report with model and hardware details.

---

**Project:** Case Study 86 · Redhill Cooperative Dairy Federation  
**Repository:** [RiteshJadhav283/LLM-RAG-Agentic-AI-Mini-Project](https://github.com/RiteshJadhav283/LLM-RAG-Agentic-AI-Mini-Project)
