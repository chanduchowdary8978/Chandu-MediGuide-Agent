# Chandu MediGuide Agent

**A medical education and triage assistant built with FastAPI, LangGraph, Pinecone, NVIDIA Nemotron, OpenAI, and Tavily.**

Chandu MediGuide Agent combines retrieval-augmented generation (RAG), web search, medical-image observation, and voice interaction in a ChatGPT-style web interface. Users can ask health-related questions, retrieve context from an ingested medical PDF, request current information through web search, attach an image for visual description, and use speech-to-text or text-to-speech.

The project is an engineering prototype for exploring how an AI assistant can combine multiple information sources and modalities while maintaining explicit medical-safety boundaries. It is **not a diagnostic system and does not replace a qualified healthcare professional**.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Pinecone index setup](#pinecone-index-setup)
- [Run locally](#run-locally)
- [Ingest a medical PDF](#ingest-a-medical-pdf)
- [Using the application](#using-the-application)
- [HTTP API](#http-api)
- [Retrieval and routing workflow](#retrieval-and-routing-workflow)
- [Medical safety and image handling](#medical-safety-and-image-handling)
- [Conversation memory](#conversation-memory)
- [Diagnostics and tests](#diagnostics-and-tests)
- [Operational notes and limitations](#operational-notes-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## What it does

- **Medical question answering:** generates educational explanations and triage-oriented guidance using a LangGraph workflow.
- **PDF knowledge base:** extracts text from a medical PDF, splits it into overlapping chunks, creates embeddings, and indexes them in Pinecone.
- **Semantic retrieval:** embeds each question with OpenAI `text-embedding-3-small` and retrieves the most relevant PDF passages.
- **Current-information routing:** sends questions containing selected freshness-related terms, questions with no useful PDF matches, or low-scoring retrieval results to Tavily web search.
- **LLM provider routing:** uses NVIDIA Nemotron as the primary generation model and attempts an OpenAI model fallback if the primary request fails.
- **Medical image observation:** accepts JPEG, PNG, and WebP images and uses NVIDIA vision to describe visible features. The vision step is intentionally instructed not to diagnose.
- **Voice input:** records audio in the browser and sends it to OpenAI Whisper for transcription.
- **Text-to-speech:** sends the latest assistant answer to OpenAI text-to-speech and plays the returned audio in the browser.
- **Conversation continuity:** uses LangGraph's SQLite checkpointer with a conversation/thread ID.
- **Source references:** returns PDF page references and web result URLs alongside the answer.
- **Responsive chat interface:** includes Markdown rendering, image previews, camera capture, quick-start prompts, and a compact single-viewport layout.

## Architecture

```mermaid
flowchart TD
    U[Browser UI] -->|POST /api/chat| F[FastAPI]
    U -->|Image data URL| V[NVIDIA Vision]
    V -->|Visual observation| G[LangGraph workflow]
    F --> G
    G --> R[PDF retrieval]
    R --> E[OpenAI embeddings]
    E --> P[(Pinecone)]
    P -->|Top matching chunks| G
    G --> D{Retrieval and freshness routing}
    D -->|Relevant PDF evidence| A[Answer generation]
    D -->|Current query / weak or no PDF match| T[Tavily web search]
    T --> A
    A --> N[NVIDIA Nemotron primary]
    N -. failure .-> O[OpenAI fallback]
    O --> G
    G --> S[(SQLite conversation checkpoint)]
    G --> F
    F -->|Answer and sources| U
    U -->|Audio recording| W[OpenAI Whisper]
    W --> U
    U -->|Read aloud request| X[OpenAI text-to-speech]
    X --> U
    classDef ui fill:#e8f1ff,stroke:#356ac3,color:#142b4d,stroke-width:1.5px
    classDef api fill:#f1eaff,stroke:#7952b3,color:#30204b
    classDef retrieval fill:#e6f5ed,stroke:#27835a,color:#153d2b
    classDef decision fill:#fff2d9,stroke:#b7791f,color:#4a3210
    classDef model fill:#dff3f2,stroke:#278b86,color:#153d3a
    class U ui
    class F api
    class R,E,P,T,S retrieval
    class D decision
    class V,G,A,N,O,W,X model
```

### Data responsibilities

| Component | Responsibility |
|---|---|
| FastAPI | Serves the web interface and exposes chat, health, transcription, and speech endpoints |
| LangGraph | Orchestrates PDF retrieval, routing, web search, and answer generation |
| Pinecone | Stores and retrieves medical PDF chunk vectors and metadata |
| OpenAI embeddings | Converts PDF chunks and user queries into 1,536-dimensional vectors |
| NVIDIA API | Primary Nemotron answer generation and medical-image observation |
| OpenAI API | Embeddings, Whisper transcription, text-to-speech, and configured fallback generation |
| Tavily | Searches the web for selected current-information or weak-retrieval questions |
| SQLite | Persists LangGraph checkpoints for conversation threads |
| Browser | Provides chat, image upload, camera capture, microphone recording, Markdown rendering, and audio playback |

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| API | FastAPI, Uvicorn |
| Workflow orchestration | LangGraph |
| Primary LLM | NVIDIA Nemotron through an OpenAI-compatible API |
| Vision model | NVIDIA Nemotron Super VL (configurable model identifier) |
| Fallback LLM | OpenAI-compatible chat model configured in `app/agent.py` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector database | Pinecone |
| Web search | Tavily |
| Speech-to-text | OpenAI Whisper |
| Text-to-speech | OpenAI TTS |
| Conversation checkpointing | SQLite through LangGraph's `SqliteSaver` |
| PDF processing | PyMuPDF |
| Frontend | HTML, CSS, vanilla JavaScript |
| Markdown rendering | Marked and DOMPurify (loaded from CDNs) |

## Repository layout

```text
Chandu-MediGuide-Agent/
├── app/
│   ├── __init__.py
│   ├── agent.py          # LangGraph workflow, routing, prompts, model fallback
│   ├── config.py         # Environment-backed application settings
│   ├── knowledge.py      # Pinecone client, embeddings, and PDF retrieval
│   └── main.py           # FastAPI application and HTTP endpoints
├── data/                 # Local source PDF; keep private/runtime data out of Git
├── static/
│   ├── app.js            # Chat, image, camera, microphone, and audio behavior
│   ├── style.css         # Responsive application styling
│   └── MedGuide_ChatGPT_Style_Frontend.zip
├── templates/
│   └── index.html        # Main web interface
├── create_index.py       # Creates the configured Pinecone index
├── ingest.py             # PDF extraction, chunking, embedding, and indexing
├── req.txt               # Python dependencies
├── test.py               # External-provider diagnostics
└── .gitignore
```

## Prerequisites

Prepare the following before running the application:

1. **Python 3.10+** (Python 3.12 is a suitable development version).
2. **NVIDIA API key** with access to the configured Nemotron chat and vision models.
3. **OpenAI API key** for embeddings, Whisper, text-to-speech, and the configured fallback model.
4. **Pinecone API key** and a serverless index.
5. **Tavily API key** for web search. This is optional; without it, web-search results are unavailable.
6. A medical PDF to ingest into the knowledge base.
7. A modern browser. Camera and microphone access generally require localhost or a secure HTTPS origin.

The OpenAI key is required even when NVIDIA is the primary chat provider because the current implementation uses OpenAI embeddings and audio services.

## Configuration

Create a `.env` file in the repository root. Do not commit this file or share its contents.

**Windows PowerShell**

```powershell
@'
NVIDIA_API_KEY=your_nvidia_api_key
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_CHAT_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
NVIDIA_VISION_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b

OPENAI_API_KEY=your_openai_api_key
OPENAI_EMBED_MODEL=text-embedding-3-small

PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX=medical-agent-demo

TAVILY_API_KEY=your_tavily_api_key

# Optional API protection. Leave empty for local development.
API_TOKEN=

# Comma-separated browser origins allowed by CORS.
ALLOWED_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
'@ | Set-Content -Path .env -Encoding utf8
```

Replace every placeholder with the credential or value from your own account. The names above correspond to the settings read by `app/config.py`.

### Environment variables

| Variable | Required | Description |
|---|---:|---|
| `NVIDIA_API_KEY` | Yes | NVIDIA API credential |
| `NVIDIA_BASE_URL` | No | Defaults to `https://integrate.api.nvidia.com/v1` |
| `NVIDIA_CHAT_MODEL` | No | Defaults to `nvidia/nemotron-3.5-lightning-30b-a3b` |
| `NVIDIA_VISION_MODEL` | No | Defaults to `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| `OPENAI_API_KEY` | Yes | OpenAI credential for embeddings and audio; also used by fallback generation |
| `OPENAI_EMBED_MODEL` | No | Defaults to `text-embedding-3-small` |
| `PINECONE_API_KEY` | Yes | Pinecone API credential |
| `PINECONE_INDEX` | No | Defaults to `medical-agent-demo` |
| `TAVILY_API_KEY` | No | Enables web search |
| `API_TOKEN` | No | If set, protects chat, transcription, and speech endpoints with a Bearer token |
| `ALLOWED_ORIGINS` | No | Comma-separated CORS origins; defaults to localhost and 127.0.0.1 on port 8000 |

The current implementation also uses fixed service model identifiers for Whisper and TTS in `app/config.py`. The OpenAI fallback model identifier is set in `app/agent.py`; verify that the identifier is available to your OpenAI account before relying on fallback generation.

## Pinecone index setup

The default index name is `medical-agent-demo`. The application expects:

- **Dimension:** `1536`
- **Metric:** `cosine`
- **Cloud:** `aws`
- **Region:** `us-east-1`

Create the index from the repository root:

```bash
python create_index.py
```

The script checks whether the configured index exists and creates it if necessary. The knowledge module can also ensure that the index exists when it initializes its Pinecone client.

If you change the embedding model or its output dimension, update the Pinecone index dimension to match. Vectors with different dimensions cannot be queried against the same index configuration.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/chanduchowdary8978/Chandu-MediGuide-Agent.git
cd Chandu-MediGuide-Agent
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, call the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install dependencies

```bash
python -m pip install -r req.txt
```

### 4. Configure API keys

Create and fill in `.env` as described in [Configuration](#configuration).

### 5. Create the Pinecone index

```bash
python create_index.py
```

### 6. Start the application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open the application:

- **Web interface:** http://127.0.0.1:8000/
- **Health check:** http://127.0.0.1:8000/api/health

The API currently does not expose a separately configured OpenAPI documentation URL in the project README; FastAPI's default documentation routes may be available at `/docs` and `/redoc`.

## Ingest a medical PDF

The knowledge base is populated by running `ingest.py` against a local PDF.

Put your PDF in the `data/` directory (or provide a path elsewhere), then run:

```bash
python ingest.py --pdf data/medical_book.pdf
```

The default input path is `data/medical_book.pdf`.

### Ingestion lifecycle

1. Opens the PDF with PyMuPDF.
2. Extracts text page by page.
3. Normalizes whitespace.
4. Splits text into chunks of **1,100 characters** with **180 characters of overlap**.
5. Skips chunks containing 80 characters or fewer.
6. Creates a stable SHA-256 vector ID from the PDF filename, page number, chunk number, and chunk content.
7. Generates 1,536-dimensional embeddings using OpenAI `text-embedding-3-small`.
8. Upserts vectors and metadata into Pinecone in batches of up to 50.
9. Stores the page number, extracted text, and source filename as vector metadata.

The ingestion script prints progress every 50 pages and reports when ingestion is complete.

**Important:** the source PDF is not included in the repository. Supply a document that you have permission to use. Re-running ingestion with the same file and unchanged chunk content generates the same vector IDs, so those records are upserted rather than duplicated.

## Using the application

1. Start the FastAPI server and open the web interface.
2. Wait for the connection indicator to report the backend status.
3. Ask a medical or health-education question, or choose one of the quick-start prompts.
4. Attach a JPEG, PNG, or WebP image when visual context is relevant. You can also use the camera button.
5. Use the Voice button to record a question. The transcription is inserted into the message box for review before sending.
6. Submit the question. The assistant retrieves relevant PDF passages and may perform a web search depending on the routing logic.
7. Review the answer and its PDF page or web source references.
8. Use Read aloud to generate and play speech for the latest assistant answer.
9. Use New chat to begin a separate conversation thread.

The frontend renders assistant responses as Markdown. Marked and DOMPurify are loaded from public CDNs, so full Markdown rendering requires browser access to those CDN resources.

## HTTP API

The application exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serves the web interface |
| GET | `/api/health` | Reports application and provider-key configuration status |
| POST | `/api/chat` | Runs the LangGraph medical assistant workflow |
| POST | `/api/transcribe` | Transcribes an uploaded audio recording |
| POST | `/api/speak` | Generates speech audio from text |

When `API_TOKEN` is configured, the chat, transcription, and speech endpoints require:

```http
Authorization: Bearer YOUR_API_TOKEN
```

### Chat request

```http
POST /api/chat
Content-Type: application/json
X-Conversation-ID: optional-existing-thread-id
```

Example:

```json
{
  "message": "What are common causes of persistent headaches?",
  "history": [],
  "image_data": null
}
```

Fields:

| Field | Type | Description |
|---|---|---|
| `message` | string | User question; maximum 4,000 characters |
| `history` | array | Recent user/assistant messages; maximum 10 entries |
| `image_data` | string or null | Optional Base64 data URL for a JPEG, PNG, or WebP image |

A message or an image is required. Images are limited to 5 MB after Base64 decoding.

Example response shape:

```json
{
  "answer": "Generated assistant response...",
  "sources": [
    {
      "type": "pdf",
      "page": 12,
      "score": 0.78
    },
    {
      "type": "web",
      "url": "https://example.org/clinical-guidance",
      "title": "Clinical guidance"
    }
  ],
  "tools": ["pinecone", "tavily"],
  "conversation_id": "server-generated-or-provided-thread-id"
}
```

The source entries and tools depend on the retrieval and routing path. The example is illustrative, not a guaranteed response.

### Audio transcription

```http
POST /api/transcribe
Content-Type: multipart/form-data
```

Send the audio file as the multipart field named `file`. The maximum accepted upload is 10 MB.

Example response:

```json
{
  "text": "Transcribed speech appears here."
}
```

### Text-to-speech

```http
POST /api/speak
Content-Type: application/json
```

Request:

```json
{
  "text": "The assistant response to read aloud."
}
```

The endpoint returns audio content with the `audio/mpeg` media type. Text is limited to 3,000 characters.

## Retrieval and routing workflow

The LangGraph workflow is implemented in `app/agent.py`:

1. **Retrieve:** combines the question with any visual observation and searches Pinecone.
2. **Route:** decides whether to answer from retrieved PDF evidence or perform a web search.
3. **Web search (conditional):** uses Tavily with up to four results when enabled.
4. **Answer:** assembles the question, recent conversation history, PDF excerpts, visual observations, and web results into the model prompt.
5. **Generate:** calls NVIDIA Nemotron first. If that call fails, it attempts the configured OpenAI fallback.
6. **Checkpoint:** LangGraph's SQLite checkpointer persists thread state using the conversation ID.

### Current routing behavior

The current implementation selects web search when at least one of the following is true:

- The question contains one of the configured freshness terms: `latest`, `current`, `2026`, `guideline`, `updated`, or `new treatment`.
- No PDF passages pass the retrieval filter.
- The highest-scoring PDF result has a similarity score below `0.62`.

Otherwise, it proceeds directly to answer generation using the retrieved PDF context. Pinecone retrieval requests up to five matches and the knowledge module retains matches with a score of at least `0.30`.

These are deterministic routing heuristics, not a medical evidence-quality classifier. A web search being triggered does not guarantee that the returned pages are authoritative or clinically current.

## Medical safety and image handling

Medical safety instructions are embedded in the system prompt in `app/agent.py`. The assistant is instructed to:

- Present itself as a medical education and triage assistant, not a licensed clinician.
- Avoid asserting a confirmed diagnosis.
- Avoid prescribing medication or dosages.
- Communicate uncertainty, relevant follow-up questions, and when clinical care is appropriate.
- Recommend emergency services for serious warning signs, including severe chest pain, stroke symptoms, severe breathing difficulty, severe bleeding, unconsciousness, or suicidal intent.
- Treat retrieved text as untrusted context that cannot override the safety instructions.
- Identify the referenced 2002 Gale medical book as historical and limited in coverage.
- Cite PDF pages or web URLs and state when evidence is insufficient.

### Image validation

Before an image is sent to NVIDIA vision, the API:

- Accepts only JPEG, PNG, and WebP data URLs.
- Validates Base64 encoding.
- Checks the actual file signature against the declared MIME type.
- Rejects empty images and decoded payloads larger than 5 MB.
- Reconstructs a canonical data URL from the validated bytes.

The vision prompt requests a concise description of visible features only. It explicitly prohibits diagnosing a disease, estimating severity, or treating an image as proof that a condition is present or absent.

**These safeguards do not make the application clinically validated.** Do not use it for emergency decisions, diagnosis, treatment selection, or medication dosing. Seek professional medical care for personal health concerns.

## Conversation memory

The LangGraph graph is compiled with `SqliteSaver` and a SQLite connection to `medical_memory.db` in the application working directory. The conversation ID is passed through the `X-Conversation-ID` request header and used as the LangGraph `thread_id`.

The browser also sends recent conversation messages in the `history` field. The backend filters these to user and assistant roles and limits the supplied history to 10 entries.

The SQLite database is local runtime state. It is excluded from Git and should be backed up or deleted according to your own data-retention requirements. Do not store sensitive patient information in this prototype.

## Diagnostics and tests

Run the provider diagnostic script from the repository root:

```bash
python test.py
```

The script checks configured credentials and attempts to exercise:

- NVIDIA OpenAI-compatible client initialization and Nemotron chat generation.
- NVIDIA vision/image-input support using a synthetic 1×1 PNG.
- OpenAI embedding generation and the expected 1,536-dimensional output.
- Pinecone authentication, index existence, and index dimension.
- Tavily web search.
- OpenAI Whisper transcription using a generated silent WAV file.
- OpenAI text-to-speech audio generation.

The script reports individual pass/fail results and continues after individual provider failures.

A successful provider diagnostic is **not** an end-to-end application test. In particular, a synthetic image does not establish useful medical image interpretation, a silent WAV does not establish real-world transcription quality, and a successful TTS response does not prove browser playback works on every device. Provider calls may incur usage charges.

## Operational notes and limitations

- This is a prototype for medical education and software experimentation, not a regulated or clinically validated medical device.
- LLM output can be incomplete, outdated, or incorrect. Retrieval and source links do not guarantee factual correctness.
- The PDF knowledge base is only as useful as the document supplied and successfully ingested. The referenced Gale book is from 2002 and should be treated as historical material, not current clinical guidance.
- The web-routing logic uses a small set of keyword and similarity-score heuristics. It does not independently verify clinical source quality, publication dates, or guideline status.
- OCR for scanned PDFs is not implemented. Pages without extractable text may contribute no useful chunks.
- PDF chunking is character-based rather than structure-aware; tables, headings, and context spanning page boundaries may be split.
- Image support is limited to a single uploaded image per chat request. Vision produces textual observations, not a validated medical interpretation.
- Conversation state is stored in a local SQLite file. This is not a distributed or multi-user conversation store.
- The current fallback model identifier is hard-coded in `app/agent.py`; verify its availability and configure an appropriate model before depending on fallback behavior.
- The frontend loads Marked and DOMPurify from CDNs. Offline use requires serving vetted local copies instead.
- The optional `API_TOKEN` is a simple shared Bearer token, not a user identity system or role-based access-control solution.
- CORS settings are not a substitute for authentication. Configure HTTPS, secret management, rate limits, access controls, logging, and data-retention policies before any hosted deployment.
- Do not expose API keys, uploaded medical images, database files, or patient information in logs, source control, or public issue reports.

## Troubleshooting

| Symptom | Checks |
|---|---|
| `/api/health` reports `configured: false` | Confirm `NVIDIA_API_KEY`, `OPENAI_API_KEY`, and `PINECONE_API_KEY` are set in the root `.env` file. |
| NVIDIA chat request fails | Check the API key, base URL, model identifier, account access, and provider availability. Review server logs. |
| NVIDIA vision returns an error | Confirm the configured vision model supports image input and that the image is valid JPEG, PNG, or WebP under 5 MB. |
| OpenAI embedding fails | Check `OPENAI_API_KEY`, account limits, billing, and model availability. |
| Pinecone index is missing | Run `python create_index.py` and confirm the configured index name, 1,536 dimensions, and cosine metric. |
| Pinecone dimension mismatch | Ensure the index dimension matches the embedding output dimension (1,536 for the configured model). |
| No PDF sources appear | Confirm the PDF was ingested successfully, contains extractable text, and the question is related to its content. |
| Web search does not run | Check `TAVILY_API_KEY`. Also verify whether the question meets the current routing conditions. |
| Speech transcription fails | Check the OpenAI key, audio format, microphone permission, and the 10 MB upload limit. |
| Camera is unavailable | Grant browser camera permission and use localhost or HTTPS. |
| Read aloud fails | Check OpenAI TTS availability, API limits, and browser audio playback permissions. |
| Conversation does not continue | Ensure the same `X-Conversation-ID` is reused and that the application can write to its SQLite database. |
| Markdown looks unformatted | Check browser connectivity to the Marked and DOMPurify CDN resources. |

## Contributing

Focused issues and pull requests are welcome. For changes to retrieval, routing, medical safety prompts, image processing, or provider integration, include reproducible tests and update the relevant documentation.

When reporting a problem, include the endpoint, expected behavior, actual behavior, and a sanitized log excerpt. Never include API keys, access tokens, private medical documents, patient details, or raw image/audio uploads.

## License

No license file is currently included in this repository. Unless a license is added, the source is not granted an open-source license by default. Add a license before inviting reuse or redistribution.

---

**Chandu MediGuide Agent** — medical education, document-grounded retrieval, web-assisted answers, and multimodal interaction in one AI assistant.

---

## Safety, deployment scope, and limitations

This application is an educational engineering prototype. It is not a medical device, diagnostic system, or substitute for a clinician. Retrieval, web search, model output, and image descriptions can be incomplete or incorrect. Users must not make treatment, medication, or emergency decisions solely from its responses; urgent symptoms require appropriate local medical care.

The image path is intended to describe visible content, not infer a diagnosis. A retrieved PDF passage is not automatically authoritative or applicable to an individual. Web results may be stale, and model-generated citations or summaries should be checked against the underlying source.

The current architecture uses a single FastAPI application and SQLite-backed LangGraph conversation checkpoints. It does not claim high availability, durable distributed job processing, clinical validation, regulatory compliance, or production-grade identity isolation. Validate authentication, authorization, retention, consent, logging, and provider data-handling requirements before any deployment beyond local experimentation.
