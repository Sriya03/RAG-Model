# RAG-Model — Helix Internal Support Assistant

A retrieval-augmented generation (RAG) system that answers customer-support-style questions
by retrieving relevant passages from a mixed-format internal knowledge base (product docs,
runbooks, resolved support tickets) and generating grounded, citation-backed answers with a
self-reported confidence level.

Built as a learning project to understand the full RAG pipeline — ingestion, chunking,
embeddings, hybrid retrieval, structured generation, and evaluation — from first principles,
not as a copy of any employer system. All data (corpus, tickets, runbooks) is synthetic,
provided as part of the checkpoint exercise.

## Architecture

```
                    ┌─────────────┐
 corpus/ (100 docs) │  ingest.py  │
 .md / .pdf / .html │             │
        │           │ load        │
        ▼           │  → chunk    │
   [load_data]      │  → embed    │
        │           │  → upsert   │
        ▼           └──────┬──────┘
  [chunk_documents]        │
        │                  ▼
        ▼            ┌───────────┐
  [embed_chunks] ───▶ │ Pinecone  │ (vector store)
        │             │  index    │
        ▼             └─────┬─────┘
  [upsert_chunks]           │
                             │
  chunks.json ◀──────────────┘ (local copy of chunk text, for BM25)
        │
        ▼
┌───────────────┐      ┌──────────────┐      ┌────────────┐
│  retrieve.py  │─────▶│ pipeline.py  │─────▶│ generate.py │
│ vector search │      │ query →      │      │ structured  │
│  + BM25       │      │  retrieve →  │      │ answer +    │
│  + RRF fusion │      │  generate    │      │ sources +   │
│  = hybrid     │      │              │      │ confidence  │
└───────────────┘      └──────┬───────┘      └────────────┘
                               │
                               ▼
                       ┌───────────────┐
                       │ evals/harness │
                       │ 50 test qs →  │
                       │ faithfulness, │
                       │ relevance,    │
                       │ context       │
                       │ precision     │
                       └───────────────┘
```

**Ingestion**: `src/ingest.py` — document loader → chunker → embedder → Pinecone vector store.
**Retrieval**: `src/retrieve.py` — hybrid search (vector similarity + BM25, combined via Reciprocal Rank Fusion).
**Generation**: `src/generate.py` — structured, grounded answer generation.
**Orchestration**: `src/pipeline.py` — chains retrieve → generate into one callable.
**Evaluation**: `evals/harness.py` — runs the 50-query test set, reports faithfulness / answer relevance / context precision.

## Chunking strategy

The corpus has three structurally different document types, so each gets its own chunking
strategy rather than one blind fixed-size rule applied everywhere:

- **Tickets (HTML, ~15 files)** — one chunk per ticket. Tickets are short, self-contained
  (a conversation + a resolution), so splitting them would fragment something already
  coherent. HTML is stripped to plain text via BeautifulSoup, with `<style>` blocks removed
  entirely before text extraction (their content is CSS, not readable text, and would
  otherwise pollute the embedding). **Known tradeoff**: flattening HTML to plain text
  discards speaker/timestamp attribution (who said what, when) — fine for "what was the
  resolution" queries since the resolution stays intact and labeled, but loses precision for
  "what did the customer try before contacting support"-style queries. A small number of
  longer tickets still exceed the 1000-character threshold and get split by the same
  size-based fallback used for PDFs — this is intentional (no ticket is exempt from the
  size cap), not a bug.

- **Product docs (Markdown, ~60 files)** — chunked along header boundaries (`#`, `##`,
  `###`), since headers are an author-given signal of where one idea ends and the next
  begins. Each chunk includes not just its own header but all *active parent headers* above
  it (e.g., a chunk under `### Mac Setup` also carries `## Installation` and `# Getting
  Started`), so retrieval and citation preserve full topical context rather than an isolated
  sub-section with no indication of what it's a sub-section *of*. If a section's combined
  text exceeds 1000 characters, it falls back to fixed-size chunking with overlap — the
  same reasoning as PDFs, applied only where a natural boundary alone would produce an
  oversized chunk.

- **Runbooks (PDF, ~25 files, some scanned)** — fixed-size chunking (1000 characters,
  100-character overlap) throughout, since there's no reliable structural signal to lean on,
  especially for scanned pages. PDF text is extracted directly (`pypdf`) when possible;
  scanned PDFs with no embedded text layer fall back to OCR (`pdf2image` + `pytesseract`).
  **Overlap is deliberately higher here than for Markdown**: runbooks are procedural
  (step N depends on step N−1), and OCR introduces noise, so an arbitrary cut point is much
  more likely to sever meaning than a Markdown header boundary would.

**General principle**: overlap amount isn't a fixed property of a file type — it's needed
wherever a chunk boundary is *arbitrary* rather than *author-given*. Markdown mostly avoids
needing it (headers are natural boundaries); PDFs almost always need it (no such boundaries
exist).

## Retrieval strategy: hybrid search

Implemented **hybrid search** (vector similarity + BM25 keyword matching, combined via
Reciprocal Rank Fusion) as the required retrieval improvement beyond plain top-k.

**Why hybrid over reranking**: this corpus's queries plausibly include exact-match lookups
— ticket numbers, error codes, exact config flag names — that embeddings represent poorly,
since there's no real "meaning" for an embedding model to assign to an alphanumeric ID.
Reranking only reorders candidates that vector search already surfaced; it can't rescue a
candidate that never made it into the shortlist. Hybrid search fixes the recall problem
(does the right chunk even make it into the candidate pool) rather than the ordering problem
that reranking fixes — for this corpus, recall was the more concretely justified gap.

**Mechanism**: BM25 (`rank_bm25`) runs over a local copy of all chunk text (cached to
`chunks.json` at ingest time, rather than re-loading/re-chunking the corpus on every query,
or awkwardly bulk-exporting from Pinecone, which is optimized for similarity search, not
bulk retrieval). Vector search queries Pinecone directly. Both return ranked top-k lists;
results are merged by Reciprocal Rank Fusion (`1/(60+rank)`, summed per chunk across both
lists), which sidesteps the problem of BM25 and cosine-similarity scores living on
incompatible scales — a chunk ranking well in *either* list, or both, surfaces near the top
of the final combined ranking.

**Observed limitation**: for the query "how do I reset SSO," hybrid search's keyword half
pulled in a password-reset ticket purely on the shared word "reset," even though SSO doesn't
use password-reset flows — a topically-adjacent-but-wrong match. A reranker layered on top
of hybrid search's shortlist would likely catch this, since it evaluates query-passage
relevance jointly rather than on keyword/vector overlap alone. Not implemented here given
time constraints; documented as a concrete next step below.

## Generation

Prompt template (in `src/generate.py`):

```
You are a support assistant. Answer the question using ONLY the context below.
If the context does not contain enough information to answer confidently, say so
explicitly rather than guessing.

Context:
{retrieved chunks, each labeled with its source filename and section}

Question: {query}

Respond in JSON with exactly these fields:
- "answer": your answer as a string
- "sources": a list of the filenames you actually used
- "confidence": "high", "medium", or "low", based on how directly the context
  supports your answer
```

**Reasoning behind the structure**: `sources` and `confidence` convert an unverifiable
"trust me" answer into a checkable one. `sources` lets both the end user (click through to
the actual doc) and the evaluator (compare retrieved doc IDs against ground truth) diagnose
*which* pipeline stage failed if an answer is wrong — retrieval (wrong docs retrieved) versus
generation (right docs retrieved, model still got it wrong). `confidence` is explicitly
grounded in "how well does the context support this," not "how plausible does this sound,"
directly countering the default LLM tendency to sound confident even when guessing.
`response_format={"type": "json_object"}` (OpenAI's structured-output mode) enforces this at
the API level rather than only hoping the prompt instruction is followed — a real, code-level
guardrail, not just a request.

**A stronger, code-level guardrail** (not yet implemented, noted as a next step): checking
the top retrieved chunk's similarity score *before* ever calling the generator, and skipping
generation entirely (returning a structured low-confidence response built from retrieval
data alone) if that score is below a threshold. This is more trustworthy than relying on the
model's self-reported confidence, since it's a deterministic check on a number the code
already computed, not something the model has to honestly introspect and report.

## Evaluation

Metrics computed per the required set:
- **Context precision** — computed deterministically (no LLM call): overlap between
  retrieved filenames and `expected_sources` from the test set.
- **Faithfulness** and **answer relevance** — computed via LLM-as-judge (`gpt-4o-mini`),
  scoring the generated answer against the retrieved context and the question.

| Metric | Score | Floor |
|---|---|---|
| Faithfulness | _[fill in after full 50-query run]_ | ≥ 0.70 |
| Context precision | _[fill in after full 50-query run]_ | ≥ 0.60 |
| Answer relevance | _[fill in after full 50-query run]_ | — |

**Representative cases**:

1. **Query: "how do I force SSO"** — hybrid search correctly retrieved the exact "Forcing
   SSO" section; generation produced a high-confidence, correctly sourced, near-verbatim
   answer. Clean success — retrieval and generation vocabulary matched.

2. **Query: "how do I reset SSO"** — hybrid search *did* retrieve a relevant SSO
   troubleshooting section, but generation returned `confidence: "low"` and `sources: []`,
   effectively refusing to answer despite relevant context being present. Diagnosis: this is
   a generation-side issue, not a retrieval failure (retrieval had the right material) — the
   model appears to have interpreted "reset" too literally against content about
   troubleshooting/configuring SSO rather than literally "resetting" it. Suggests the query
   itself has a vocabulary gap with the corpus; query rewriting (expanding "reset SSO" to
   include "SSO troubleshooting," "fix SSO login") would likely help more than changing
   retrieval or generation in isolation.

3. _[Add a third case after running the full eval — pick one from the 50 test queries where
   context_precision was low, and diagnose whether it's a retrieval or generation issue.]_

## How to run

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# set OPENAI_API_KEY and PINECONE_API_KEY in .env
python -m src.ingest
python -m src.pipeline
python -m evals.harness
```

## What I'd do with another week

Ranked by expected impact:

1. **Add a reranker on top of hybrid search's shortlist** — directly addresses the observed
   keyword-overlap false positive (password-reset ticket surfacing for an SSO query); highest
   expected quality improvement for the effort involved.
2. **Query rewriting/expansion before retrieval** — motivated by the "reset SSO" failure
   case; would bridge vocabulary gaps between how users ask questions and how the corpus is
   worded, likely fixing that specific failure mode at its source rather than downstream.
3. **Code-level retrieval-confidence guardrail** — skip the generation call entirely when
   top retrieved similarity is below a threshold, returning a structured low-confidence
   response built directly from retrieval data. Cheaper (saves an LLM call) and more
   trustworthy than relying on the model's self-reported confidence.
4. **Section-level metadata for HTML tickets** — currently only Markdown chunks carry
   structured header/section metadata; tickets lose speaker/timestamp attribution entirely
   when flattened. Worth adding if "who said what" queries turn out to matter in practice.
5. **Batch embedding calls more aggressively and cache across ingest runs** — currently
   re-embeds every chunk on every ingest run; incremental re-ingestion (only re-embed
   changed documents) would matter a lot at real production scale and update frequency.
6. **Eval harness efficiency** — currently calls `hybrid_search` twice per test query (once
   directly for context, once inside `answer_query`); wiring `pipeline.py` to return
   retrieved chunks alongside the final answer would cut this in half.
