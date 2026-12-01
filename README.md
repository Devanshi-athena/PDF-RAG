# PDF RAG Assistant

A local PDF question-answering app with a React/Vite frontend and a FastAPI backend.
Each thread holds one PDF, its own chat history and its own isolated search index.
Answers come only from the uploaded PDF and cite page numbers.

It is built for long, structured documents - policies and guidelines, technical
reports, research papers and programme documents of hundreds of pages - and handles
direct questions, multi-part questions, comparisons, analysis questions, structural
questions ("how many chapters?", "list the annexes") and short or vague questions.

- **Live demo (frontend):** https://pdf-rag-assistant-athena.netlify.app/
- **Repository:** https://github.com/Devanshi-athena/PDF-RAG

## Features

- One PDF per thread, with its own chat history and isolated search index
- Answers grounded only in the PDF, with `[Page N]` citations and a list of source pages
- Streaming answers
- Structural questions (counts, lists, table of contents, "where is X discussed?")
  answered instantly from the detected document structure, without a model
- Hybrid search (embeddings + BM25 keywords) with section-aware context expansion
- Abstains ("I couldn't find that in the uploaded PDF.") instead of guessing
- Voice questions (Whisper speech-to-text) and a Listen button (browser text-to-speech)
- Every model and provider configurable from `.env`

## End-to-end pipeline

```mermaid
flowchart TD
    subgraph Frontend [React / Vite - Netlify]
        U[User] -->|upload PDF| UP[Upload]
        U -->|type or speak question| Q[Question box]
    end

    subgraph Ingestion [Backend: upload, once per PDF]
        UP --> V[Validate PDF - size, text layer]
        V --> X[pdf_service: PyMuPDF layout extraction<br/>clean headers/footers, join lines, rebuild tables]
        X --> S[document_structure: chapters, sections, annexes,<br/>captions, tables, section roles]
        S --> C[Section-aware chunks<br/>1000 chars, 150 overlap]
        C --> E[Embeddings<br/>all-MiniLM-L6-v2 via HF API or local]
        E --> DB[(ChromaDB collection per thread<br/>+ in-memory NumPy + BM25 index)]
        S --> SJ[data/structure/thread_id.json]
    end

    subgraph Answering [Backend: every question]
        Q -->|audio| ASR[Whisper on HF] --> Q
        Q --> R[query_router: intent + mode]
        R -->|count / list / lookup / locate| ST[Answer from structure - no model]
        R -->|explain / compare / scoped / page / overview| SEC[Collect section or page text]
        R -->|open question| H[Hybrid search: cosine + BM25, RRF fusion]
        H --> AB{Relevant enough?}
        AB -->|no| NF[I couldn't find that in the uploaded PDF.]
        AB -->|yes| CB[context_builder: expand, de-duplicate, budget, page markers]
        SEC --> CB
        CB --> LLM[Llama-3.1-8B-Instruct via HF Inference Providers]
        LLM -->|streamed answer + cited pages| OUT[Chat window]
        ST --> OUT
        NF --> OUT
    end

    DB --> H
    SJ --> R
```

## Project structure

```text
backend/
  main.py               FastAPI app and API routes
  config.py             Reads all settings from .env
  pdf_service.py        PDF validation and layout-aware text extraction (PyMuPDF)
  document_structure.py Outline, sections, units, captions, tables, chunking
  ingestion.py          Upload pipeline: extract -> structure -> chunk -> embed -> store
  vector_store.py       ChromaDB + in-memory vector/BM25 index, embedding backends
  query_router.py       Classifies questions (intent and mode)
  context_builder.py    Builds the model context from search hits and sections
  chat_service.py       Orchestrates answering, prompts, model calls, streaming
  speech_service.py     Whisper speech-to-text
  thread_store.py       Threads and chat history (JSON file)
  models.py, errors.py  API schemas and error handling
  tests/                Pytest suite (generated PDFs, fake models)
frontend/
  src/App.jsx           Chat UI, threads sidebar, upload, voice, streaming
  src/styles.css        Styles
docs/architecture.md    Detailed design notes
data/                   Runtime data (git-ignored): PDFs, Chroma index, structure, threads
```

## Stack

| Part | Technology |
|---|---|
| Frontend | React, Vite; browser `SpeechSynthesis` for the Listen button |
| Backend | FastAPI, Uvicorn |
| PDF reading | PyMuPDF (text, fonts, positions); text-layer PDFs only - no OCR |
| Search index | ChromaDB (on disk) plus an in-memory NumPy vector index and BM25 keyword index |
| Models | Hugging Face Inference Providers, or free OpenAI-compatible APIs (Google Gemini, Groq, Cohere), configured in `.env` (see below) |

## Models

All models and providers are set in `.env`; none are hard-coded. The defaults in
`.env.example` are the lowest-cost options, so a demo fits in a Hugging Face
account's monthly included credits.

| Role | Default | Provider | Required |
|---|---|---|---|
| Answers | `meta-llama/Llama-3.1-8B-Instruct` | `novita` | Yes |
| Embeddings (search by meaning) | `sentence-transformers/all-MiniLM-L6-v2` | `hf-inference` (or local) | Yes |
| Speech-to-text | `openai/whisper-large-v3-turbo` | `hf-inference` | Only for voice questions |
| Second model for analysis-type questions | empty = the answer model | `HF_ANALYSIS_PROVIDER` | No |
| Reranker | empty = off | runs locally | No |

Counting chapters, listing sections, finding where a topic is discussed and reading
tables are done by code, not by a model.

### Free setup (no Hugging Face credits)

Any OpenAI-compatible API can replace Hugging Face, one part at a time. The free
combination used for the live demo:

| Role | Model | Provider (free tier) | Settings |
|---|---|---|---|
| Answers | `gemini-3.5-flash-lite` | Google AI Studio | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| Backup answers (used on rate limit / quota / overload) | `openai/gpt-oss-20b` | Groq | `LLM_FALLBACK_BASE_URL`, `LLM_FALLBACK_API_KEY`, `LLM_FALLBACK_MODEL` |
| Embeddings | `embed-v4.0` | Cohere (trial key) | `EMBEDDING_BACKEND=openai`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_BATCH_SIZE=96` |
| Speech-to-text | `whisper-large-v3-turbo` | Groq | `ASR_BASE_URL`, `ASR_API_KEY`, `ASR_MODEL` |
| Text-to-speech | browser `SpeechSynthesis` | the browser | none |

Get the keys at https://aistudio.google.com/apikey, https://console.groq.com/keys and
https://dashboard.cohere.com/api-keys,
then copy `.env.example` to `.env` and replace the two placeholder keys. Free tiers
have per-minute and per-day limits (see your project's limits in AI Studio and the Groq
console); embedding requests wait and retry automatically on rate limits (using the provider's
Retry-After when given), so large uploads slow down rather than fail. Model names
change over time: if one is not available to your key, pick another from the
provider's model list. Changing the embedding model requires re-uploading PDFs.

Embeddings were benchmarked on a 114-page report (546 chunks) and a 464-page document (2,184
chunks): Cohere's trial took 18 s and 4.3 min, Gemini's free tier about 5 min for the 114 pages.
A Cohere trial key allows about 1,000 calls a month: an upload uses one call per 96 chunks and
each question one call. Gemini embeddings (`gemini-embedding-001`, batch size 32) remain an option.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `HF_TOKEN` in `.env` (create one at https://huggingface.co/settings/tokens).
Do not commit `.env`.

Optional:

- Local embeddings or a reranker (`EMBEDDING_BACKEND=hybrid` or `local`,
  `RERANKER_MODEL`): `pip install sentence-transformers`.

Start the backend from the repository root:

```powershell
uvicorn backend.main:app --reload
```

Start the frontend in another terminal:

```powershell
cd frontend
npm install
npm run dev
```

The frontend calls `http://localhost:8000/api` by default; set `VITE_API_URL` to change it.

## How it works

**Uploading a PDF** (once per document)

1. PyMuPDF reads every page with its layout. Headers, footers and page numbers are
   removed, wrapped lines are joined (also in two-column papers), ligatures are
   normalised, and tables are rebuilt as rows (`Name | Dept | Score`).
2. The document's structure is detected: chapters, parts, sections, annexes,
   articles and labelled items such as "Recommendation 11", with their numbers and
   pages, plus figure/table captions, tables and section roles (summary, methods,
   findings, recommendations, budget...). Bookmarks are used when the PDF has them,
   otherwise heading fonts and numbering. Contents pages and running titles are not
   treated as sections.
3. The text is cut into ~1,000-character pieces that never cross a section boundary.
4. Each piece is embedded and stored. The structure is saved as
   `data/structure/<thread_id>.json`.

**Asking a question** (every time)

1. The question is classified (`backend/query_router.py`):
   - **Structural** - counts and lists of chapters/annexes/recommendations/pages/tables,
     the table of contents, sub-sections of a section, titles, and "which section
     discusses X?" are answered from the saved structure instantly, without a model.
   - **References** - "chapter 3", "Part Two", "Annex B", "Article 5",
     "section 3.2.4", "AC-2", "Table 2", "page 12" or a section title (typos tolerated)
     focus the answer on that part of the document.
   - **Overview** - "what does the document contain?" uses the abstract/executive
     summary, the outline and the start of every chapter.
   - **Open questions** get a mode: direct, multi-part (each part searched
     separately), comparison (evidence gathered per side), analysis (wider context,
     inferences marked), enumeration, or ambiguous (each meaning covered).
2. Search combines meaning (embeddings) and keywords (BM25), then widens the best
   matches to their whole section or neighbouring text. If nothing matches, the app
   replies "I couldn't find that in the uploaded PDF." without calling a model.
3. The model receives only that text and must answer from it, cite `[Page N]` and say
   when something is not in the PDF. The answer streams to the screen with the cited
   pages as sources.

Comparisons ("compare", "difference between") are answered as a table with one column per
item and page citations in the cells; other answers use a table when several items share
the same attributes. The chat window renders these as real tables.

Answer length follows the question: "briefly" or "in 5 points" gives a short answer,
"in detail" a full one, and everything else only as long as needed. A guard stops the
model if it starts repeating itself. Long sections asked "in detail" are explained from
per-sub-section summaries, and chapter ranges
("explain chapters 10-20") are summarized chapter by chapter in parallel; both are
cached. Follow-up questions ("summarize it") refer back to the previous question's
section. Details are in [docs/architecture.md](docs/architecture.md).

## Configuration

All settings are read from `.env` by `backend/config.py`.

**Models and providers**

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face token |
| `HF_CHAT_MODEL` | Model that writes answers |
| `HF_PROVIDER` | Provider for the answer model (`novita` in the example); empty lets Hugging Face choose |
| `HF_ANALYSIS_MODEL` | Optional second model for analysis, comparison, multi-part, list and vague questions; empty = answer model |
| `HF_ANALYSIS_PROVIDER` | Provider for `HF_ANALYSIS_MODEL`; empty = `HF_PROVIDER` |
| `EMBEDDING_MODEL` | Embedding model |
| `HF_EMBEDDING_PROVIDER` | Provider for API embeddings; default `hf-inference` |
| `EMBEDDING_BACKEND` | `hf` (API), `hybrid` (documents via API, questions locally - fastest answers) or `local` (no API use; slower indexing) |
| `RERANKER_MODEL` | Optional local cross-encoder, e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `HF_ASR_MODEL` | Speech-to-text model |
| `HF_ASR_URL` | Speech-to-text endpoint |
| `TEMPERATURE` | Answer randomness; default `0` |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | OpenAI-compatible answer provider (e.g. Gemini). When set, replaces `HF_CHAT_MODEL`/`HF_PROVIDER` |
| `LLM_FALLBACK_BASE_URL` / `LLM_FALLBACK_API_KEY` / `LLM_FALLBACK_MODEL` | Optional second provider tried once when the first returns 402/429/5xx |
| `EMBEDDING_BACKEND=openai` + `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` | Embeddings from an OpenAI-compatible API; `EMBEDDING_MODEL` is the model name there |
| `EMBEDDING_DIMENSIONS` | Optional smaller embedding size, if the provider supports it |
| `ASR_BASE_URL` / `ASR_API_KEY` / `ASR_MODEL` | OpenAI-compatible speech-to-text (e.g. Groq Whisper) |

**Retrieval and answer size**

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Size of indexed text pieces |
| `EMBEDDING_BATCH_SIZE` / `EMBEDDING_WORKERS` | `32` / `4` | Embedding batch size and parallel requests during upload |
| `TOP_K` | `6` | Best matches used before widening the context |
| `RETRIEVAL_MIN_SIMILARITY` | `0.30` | Below this (and with few keyword matches) the app says "not found"; tuned for MiniLM |
| `QA_CONTEXT_CHARS` | `14000` | Context for normal questions |
| `ANALYSIS_CONTEXT_CHARS` | `22000` | Context for multi-part, comparison and analysis questions |
| `EXPLAIN_CONTEXT_CHARS` | `28000` | Context for explaining or comparing sections |
| `RANGE_UNIT_CONTEXT_CHARS` | `8000` | Context per chapter when summarizing a range |
| `OVERVIEW_CONTEXT_CHARS` | `20000` | Context for "what does the document contain" |
| `MAX_ANSWER_TOKENS` | `1000` | Answer length (explanations get up to 50% more) |
| `LLM_WORKERS` | `8` | Parallel model calls for chapter ranges and long sections |
| `MAX_UNITS_PER_REQUEST` | `25` | Most chapters summarized in one answer |

**Storage and limits**

| Variable | Default | Purpose |
|---|---|---|
| `CHROMA_DIR` | `data/chroma` | Search index |
| `STRUCTURE_DIR` | `data/structure` | Document structure and cached summaries |
| `DOCUMENTS_DIR` | `data/documents` | Uploaded PDFs |
| `THREADS_FILE` | `data/threads.json` | Threads and chat history |
| `MAX_PDF_BYTES` | `52428800` (50 MB) | Upload size limit |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/threads` | Create a thread |
| GET | `/api/threads` | List threads |
| GET | `/api/threads/{id}` | Get a thread with its messages |
| DELETE | `/api/threads/{id}` | Delete a thread, its PDF, index and structure |
| POST | `/api/threads/{id}/document` | Upload and index a PDF |
| GET | `/api/threads/{id}/document` | Document details |
| POST | `/api/threads/{id}/chat` | Ask a question (complete answer) |
| POST | `/api/threads/{id}/chat/stream` | Ask a question (streamed answer; used by the frontend) |
| POST | `/api/threads/{id}/transcribe` | Speech-to-text for voice questions |

## Thread isolation

Each thread has a UUID. Its PDF is `data/documents/<thread_id>.pdf`, its index is the
Chroma collection `thread_<thread_id_without_hyphens>`, and its structure and cached
summaries are `data/structure/<thread_id>.json` and `.digests.json`. Questions search
only the active thread. Deleting a thread removes all of these and its messages.
Threads indexed by an older version are re-indexed from the saved PDF on their first
question.

## Tests

```powershell
pytest backend\tests
cd frontend
npm run build
```

The tests use generated PDFs and fake models (no Hugging Face calls). They cover
layout extraction (columns, tables, captions, contents pages, numbering), structure
detection, question routing, structural answers, context building for every
question type, abstention, source filtering, re-indexing, thread isolation and the API.

The app lives in `backend/` and `frontend/`. `dump/` (git-ignored) holds archived
material that the app does not use: the old Streamlit prototype, previous runtime
data, obsolete tests and caches.

## Deployment

The frontend is a static Vite build and is hosted on Netlify. The backend is a separate
FastAPI service and must be hosted somewhere Netlify's page can reach over HTTPS
(for example Render, Railway, Fly.io or a Hugging Face Space).

1. Deploy the backend with `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` and
   set the same variables as in `.env` (the free setup's keys, or `HF_TOKEN`) in the
   host's environment settings. CORS is open to all origins.
2. On Netlify set: base directory `frontend`, build command `npm run build`, publish
   directory `frontend/dist`, and the environment variable
   `VITE_API_URL=https://<your-backend-host>/api`. Redeploy after changing it, since
   Vite bakes the value in at build time.

Render's free plan sleeps after 15 minutes without traffic (the first request then takes
about a minute) and does not keep files across restarts or redeploys, so uploaded PDFs
and threads can disappear. Before a demo, open `https://<backend>/api/health`, wait for
it to answer, then upload the PDFs. It has 512 MB RAM: test the largest demo PDFs first.

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `Hugging Face inference credits are exhausted for this token (402 Payment Required)` (older versions showed only `Hugging Face embedding generation failed.`) | The HF account behind `HF_TOKEN` has used up its monthly included Inference Providers credits. This affects embeddings **and** answers. | Add pre-paid credits at https://huggingface.co/settings/billing, or create a token on another account with credits and put it in `HF_TOKEN` (locally in `.env`, on the deployed backend in its environment settings), then restart the backend. |
| `Hugging Face rejected HF_TOKEN (401)` | Token missing, mistyped or revoked | Create a new token at https://huggingface.co/settings/tokens with the "Make calls to Inference Providers" permission. |
| `... rate limited ...` (429) | Too many requests in a short time | Wait and retry; lower `EMBEDDING_WORKERS` for large PDFs. |
| `HF_TOKEN is required for document embeddings` | `HF_TOKEN` not set | Add it to `.env` / the backend host's environment. |
| `The language model is rate limited or its free daily quota is used up` | Free-tier limit reached on the answer provider | Wait a minute; set the `LLM_FALLBACK_*` provider; lower `LLM_WORKERS` and `MAX_UNITS_PER_REQUEST`. Daily limits reset at midnight Pacific (Gemini). |
| `The embedding API is rate limited ...` | Free embedding limit still exceeded after about five minutes of retries, or the monthly trial calls are used up | Lower `EMBEDDING_WORKERS` to 1 and upload again; check usage in the Cohere dashboard. |
| `... rejected the API key` / `EMBEDDING_API_KEY is required` | Key missing or wrong | Check the keys in `.env` / Render's Environment tab. |
| Upload works locally but not on the live site | `VITE_API_URL` not set on Netlify, or backend asleep/down | Set `VITE_API_URL` and redeploy; check `GET /api/health` on the backend. |

To save API credits, embeddings can run without the API: `pip install sentence-transformers`
and set `EMBEDDING_BACKEND=local` (or `hybrid`). Answers still need HF credits.

The backend logs the full Hugging Face error for any other embedding failure
(`[ERROR] embedding request failed: ...`).

## Known limitations

- Answer models are called through an API (Hugging Face credits, or a provider's free
  tier with its rate limits); there is no fully offline answer model.
- `novita` serves Llama-3.1-8B with a 16k-token context; keep the `*_CONTEXT_CHARS`
  limits near their defaults with that provider.
- Images and charts are not read; figure questions use captions and surrounding text.
- No OCR: pages without a text layer (scanned pages, image-only covers) are skipped, and fully scanned PDFs are rejected.
- JSON thread storage is meant for local single-user use; there is no authentication.
- Browser speech quality depends on the browser and operating-system voices.
