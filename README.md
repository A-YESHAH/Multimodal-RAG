# Multimodal RAG over PDFs

A retrieval-augmented question-answering system for PDFs — built to handle
**text, tables, and figures together**, not just plain text. Upload a PDF,
ask questions about it in plain English, and get answers grounded in the
document's actual content, with the specific pages, tables, and figures
that were used to generate the answer shown alongside it.

Runs fully locally: local embeddings, local reranking, local image search,
and local generation via [Ollama](https://ollama.com) — no data leaves your
machine, and no API keys are required.

## Why this exists

Most PDF RAG tutorials only handle plain text. Academic papers and technical
documents usually aren't plain text — they have structured tables (numbers,
metrics, results) and figures (architecture diagrams, charts) that carry
just as much information as the prose. Flattening a table into plain text
loses its row/column structure, and ignoring figures loses a whole modality
of the document. This project keeps tables structured (as HTML, so the LLM
can read rows/columns correctly) and retrieves figures via CLIP-based
image search, so both are searchable and answerable alongside the text.

## How it works

**Ingestion** (`ingest.py`)

- Parses the PDF with [`unstructured`](https://unstructured.io) using its
  `hi_res` layout-detection strategy, which separates the document into
  text, table, and image elements — and locates each one's page number.
- Drops references/bibliography sections and journal boilerplate
  (submission dates, DOIs, copyright notices) that add noise without
  answer-bearing content.
- Chunks text by section heading (`chunk_by_title`), keeps tables whole
  (never split mid-table), and extracts figures to disk.
- Builds two separate vector databases:
  - **Text + tables** → embedded with `BAAI/bge-m3` (dense text embeddings)
  - **Images** → embedded with CLIP (a different, incompatible vector
    space from text embeddings, so it lives in its own store)

**Retrieval** (`retrieval.py`) — hybrid search with reranking

- **Dense search**: cosine similarity over BGE embeddings — good at
  semantic/paraphrased matches.
- **BM25 search**: keyword/term-frequency matching — good at exact terms,
  numbers, and technical vocabulary that dense embeddings can blur
  (e.g. "F1-score: 0.943"), which matters a lot for table-heavy content.
- **Reciprocal Rank Fusion** merges both rankings, so a result strong in
  either search method gets surfaced.
- **Cross-encoder reranking** (`bge-reranker-v2-m3`) does a final precision
  pass over the fused candidates, scoring the question against each
  candidate directly rather than relying on vector proximity alone.
- **Image retrieval** combines CLIP text→image similarity search with a
  distance threshold (so irrelevant images aren't shown just to fill a
  quota) and page co-location (pulling in figures that sit on the same
  page as the top-ranked text result).

**Generation** (`llm.py`)

- Builds a context block from the retrieved text and tables (tables passed
  as sanitized HTML so the LLM can correctly read row/column structure)
  and asks a local Ollama model (`llama3.2` by default) for a grounded
  answer, instructed to say when something isn't in the document rather
  than guessing.

**Two interchangeable front-ends** (use one at a time):

- `app.py` — Streamlit UI
- `server.py` + `frontend/` — a FastAPI backend with a plain HTML/CSS/JS
  frontend. Ingestion runs in a background thread with a pollable status
  endpoint, so long processing (PDF parsing can take 20–40+ minutes on
  `hi_res`) never holds open a connection that can time out and disconnect
  the browser, unlike Streamlit's persistent WebSocket.

## Project structure

```
config.py       — every setting lives here; nothing else redefines them
ingest.py       — PDF → text/table/image extraction → vector databases
retrieval.py    — hybrid search, reranking, image search
llm.py          — context building + Ollama generation
app.py          — Streamlit front-end
server.py       — FastAPI backend for the HTML/JS front-end
frontend/       — index.html, style.css, app.js
requirements.txt
```

`db/` and `extracted_images/` are generated automatically by `ingest.py`
and are gitignored — never commit them.

## 1. Install

### System dependencies (required by `unstructured` for PDF parsing)

**Windows:**

1. Install Tesseract OCR — the UB-Mannheim build: https://github.com/UB-Mannheim/tesseract/wiki
2. Install Poppler — Windows binaries: https://github.com/oschwartz10612/poppler-windows/releases
3. Add both to PATH: `C:\Program Files\Tesseract-OCR` and the `Library\bin`
   folder inside wherever you extracted Poppler. Restart your terminal
   afterward.
4. Verify: `tesseract --version` and `pdftoppm -v` should both print a
   version, not "not recognized."

   If PATH continues to cause issues, set `TESSERACT_CMD` in `config.py`
   directly to your `tesseract.exe` path — see the note in that file.

**macOS:**

```bash
brew install tesseract poppler
```

**Linux (Debian/Ubuntu):**

```bash
sudo apt-get install poppler-utils tesseract-ocr -y
```

### Python dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If you're on Windows and hit `pip install` permission errors, you likely
don't need `--break-system-packages` (that's for Linux system Python) —
just make sure your virtual environment is activated first.

### Ollama (for answer generation)

Install from https://ollama.com, then pull the model this project uses by
default (see `config.py` → `OLLAMA_MODEL`):

```bash
ollama pull llama3.2
```

Ollama usually runs as a background service after install (check your
system tray on Windows). If `ollama serve` says the port is already in
use, that means it's already running — you don't need to start it again.

## 2. Run

Pick **one** of the two front-ends below — don't run both against the same
project folder at once, and don't mix ingestion methods (see
Troubleshooting → "Old document's content keeps showing up").

### Option A — Streamlit

```bash
streamlit run app.py
```

Open the local URL it prints, upload a PDF in the sidebar, click
**Process this PDF**, then ask questions once it's ready.

### Option B — HTML/JS + FastAPI

```bash
python server.py
```

Open `http://localhost:8000`, upload a PDF, watch it process in the live
log panel, then ask questions.

## Configuration

`config.py` is the single place to tune behavior — notably:

- `IMAGE_MAX_DISTANCE` — how strict image relevance filtering is (lower =
  stricter). Tune by checking printed distances in `retrieval.py`'s CLI
  mode (`python retrieval.py`) for a few known-relevant vs
  known-irrelevant queries on your own PDFs.
- `TOP_K`, `DENSE_CANDIDATES`, `BM25_CANDIDATES` — retrieval breadth/depth.
- `OLLAMA_MODEL` — swap for any model you've pulled with `ollama pull`.
- `TESSERACT_CMD` — explicit path to `tesseract.exe`, if PATH-based
  discovery isn't working (common on Windows).

## Running ingestion/retrieval standalone (debugging)

```bash
python ingest.py path\to\file.pdf   # always pass a path explicitly — see below
python retrieval.py                  # interactive query loop against the last-built DB
python llm.py                        # interactive query + answer loop
```

## Troubleshooting

**"Old document's content keeps showing up after uploading a new PDF"**
Almost always one of two causes:

1. `python ingest.py` was run with **no path argument** — it silently
   falls back to `config.DEFAULT_PDF_PATH`, re-indexing whatever the
   default PDF is instead of the one you meant. Always pass a path:
   `python ingest.py path\to\file.pdf`.
2. Mixing ingestion methods — e.g. running the CLI directly while
   Streamlit is also open in another window. Streamlit caches its
   `Retriever` in memory and only refreshes it when ingestion happens
   _through the app itself_. Stick to one method per session; if you do
   mix them, fully restart the app afterward.

**`tesseract is not installed or it's not in your PATH`**
`unstructured`'s OCR step uses its own bundled fork, `unstructured_pytesseract` —
this is a _different_ package from plain `pytesseract`, with its own
separate path setting. Set `config.TESSERACT_CMD` to your `tesseract.exe`
path; `ingest.py` patches the correct package automatically from that
setting. Verify with:

```bash
python -c "import ingest; import unstructured_pytesseract; print(unstructured_pytesseract.pytesseract.get_tesseract_version())"
```

**`get_model() got an unexpected keyword argument 'extract_images_in_pdf'`**
Version mismatch between `unstructured` and `unstructured-inference` — they
must be upgraded together:

```bash
pip uninstall unstructured unstructured-inference -y
pip install "unstructured[pdf]"
```

**`'BaseModelOutputWithPooling' object has no attribute 'squeeze'`**
`transformers` 5.x changed `CLIPModel.get_image_features()` /
`get_text_features()` to return a wrapped object instead of a raw tensor
(the real embedding is at `.pooler_output` on that object). Already
handled in `ingest.py`/`retrieval.py` via an `isinstance` check — if you
see this, you're running an outdated copy of those files.

**`ollama serve` → "bind: Only one usage of each socket address..."**
Ollama is already running in the background (check your system tray) —
this isn't an error, just skip `ollama serve` and go straight to running
the app.

**Streamlit disconnects during PDF processing**
`hi_res` parsing on a long document can take 20–40+ minutes, which can
outlast Streamlit's WebSocket connection. Switch to Option B (FastAPI +
HTML/JS) above — it polls over plain HTTP instead of holding a connection
open, so long processing can't disconnect it.
