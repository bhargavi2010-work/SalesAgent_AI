# SalesAgent AI — Enterprise AI Sales Enablement Platform

An end-to-end **Python AI Sales Enablement Platform** combining **Product-Isolated Hybrid RAG**, **Persona-Aware Google Gemini LLM Orchestration**, **Neural Text-to-Speech (TTS)**, **Multi-Style HD `.mp4` Video Generation**, **Live AI Sales Q&A**, **Lead Intelligence CRM**, and **Real-Time Analytics**.

---

## Key Features

1. **Overview Dashboard & Real-Time Analytics**
   - Live KPIs computed directly from SQLite (`Total Videos Generated`, `Knowledge Documents`, `Active Leads`, `Buyer Questions`, `Render Success Rate`, `Avg Q&A Latency`), 7-day generation charts, intent breakdowns, and persistent job retry controls.
2. **3-Column Video Studio (`.mp4`)**
   - Configure **Product**, **Buyer Persona** (`CFO`, `CTO`, `VP of Sales`, `HR Manager`, etc.), **Industry**, **Company Name**, **Business Challenges**, and **Presentation Style** (`Audio-Reactive AI Presenter`, `Voiceover + Product Showcase`, `Executive Slide Presentation`).
   - Edit, reorder, delete, or regenerate individual storyboard slides with source citations, approve the storyboard, and render validated `1280×720` H.264/AAC MP4s with branded intro/outro bumpers, crossfades, and dynamic audio loudness normalization.
3. **Live AI Sales Assistant & Strict Grounding Guardrails**
   - Detects buyer intent (`Pricing`, `Security`, `Integration`, `ROI`, `Onboarding`, `Objection`), links interactions to CRM leads, responds with an audio-reactive video presenter, displays page/section citations, and explicitly abstains when the Knowledge Base lacks verified evidence.
4. **Enterprise Knowledge Base & Hybrid RAG Explorer**
   - Persistent SQLite chunk & embedding store (`gemini-embedding-001` + Okapi BM25 hybrid retrieval + metadata reranking), SHA-256 duplicate detection, document versioning, file-type/size validation, **direct text/paste Knowledge Base entry (no file required)**, **dynamic `+ New Product` custom category creation**, and live RAG debugging.
5. **Leads & Prospects CRM**
   - Capture leads, track linked buyer questions and demos, review AI-estimated buying interest alongside salesperson overrides, and manage follow-up statuses.

---

## AI System Architecture

```mermaid
flowchart LR
    KB["Documents (.pdf / .txt / .md)"] --> Proc["Page/Section Chunker + SHA-256 Versioning"]
    Proc --> DB["SQLite Store (Product-Isolated Chunks + Gemini Embeddings)"]
    User["Buyer Query / Demo Config"] --> Hybrid["Hybrid Retrieval (Dense + BM25) + Reranking"]
    DB --> Hybrid
    Hybrid -->|"Calibrated Evidence Check"| LLM["Sales Intelligence Agent (Gemini 3.5 Flash-Lite)"]
    LLM -->|"Storyboard / Grounded Answer"| TTS["Neural TTS (edge-tts) + Audio Features"]
    TTS --> Video["Multi-Style Video Renderer (Pillow + FFmpeg + dynaudnorm)"]
    Video --> Out["Enterprise SaaS UI (7 Pages) + Swagger /docs + HD MP4"]
```

---

## AI/ML Concepts Implemented (Interview Talking Points)

| AI Component | Implementation in This Project | Why It Matters |
| :--- | :--- | :--- |
| **Knowledge Base & Chunking** | Section-aware Markdown/PDF loader + sliding-window overlap (`src/rag_engine.py`) | Preserves document structure and context boundaries before indexing. |
| **Embeddings & Vector Store** | Dense semantic embeddings via `gemini-embedding-001` with cosine similarity + automatic TF-IDF bigram fallback (`src/rag_engine.py`) | Fast semantic retrieval with zero-downtime offline resilience. |
| **RAG Grounding & Guardrails** | Strict system instructions + source citation tracking (`src/llm_agent.py`) | Prevents hallucinated pricing, metrics, or features during live sales demos. |
| **Structured LLM Output** | JSON schema generation via `gemini-3.5-flash-lite` (`response_mime_type="application/json"`) | Reliably converts LLM reasoning into synchronized slides, metrics, and narration. |
| **Conversation Memory** | Multi-turn context window passed to the LLM in Live Q&A | Enables natural follow-up questions without repeating context. |
| **Multimodal Speech & Video** | Neural TTS (`edge-tts`) -> PCM RMS & brightness extraction -> 24 FPS audio-reactive photorealistic Male/Female studio presenters + H.264/AAC MP4 (`src/tts_engine.py`, `src/video_generator.py`) | Animates audio-reactive studio portraits, voice waveform, and burned-in captions synchronized to spoken audio. |

---

## Quick Start

### 1. Create a Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Your Free Google Gemini API Key (Optional for Testing)
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and add your key:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   ```
> **Note:** Even without an API key, the app runs in **Offline RAG Fallback Mode** (TF-IDF Vector Store + deterministic RAG scripts + full TTS/MP4 rendering) so you can test and demo everything immediately.

### 3. Launch the AI Video Studio (FastAPI + HTML/CSS/JS — Recommended)
```powershell
python server.py
```
Then open:
- **Studio Web UI:** http://localhost:8080
- **Interactive REST API Docs (Swagger):** http://localhost:8080/docs

### 4. Automated Verification Suite & Secondary Interfaces
- **Run Platform Verification Suite** (with `server.py` running):
  ```powershell
  python tests/test_platform.py
  ```
- **Streamlit Web App (Legacy Secondary UI):**
  ```powershell
  streamlit run app.py
  ```
- **One-Command CLI Video Generator** (`pulsecrm_ai`, `finflow_ai`, or `skillforge_ai`):
  ```powershell
  python generate_sample_demo.py pulsecrm_ai
  ```
  Generated HD videos are saved in `outputs/`.

---

## Project Structure

```text
├── server.py                     # FastAPI REST API + Static SaaS Server (primary entrypoint)
├── web/                          # 7-Page Enterprise SaaS UI (HTML5 + CSS3 + Vanilla JS)
│   ├── index.html                # Overview, Video Studio, Live AI Sales, Leads, KB, Analytics, Settings
│   ├── styles.css                # Light SaaS theme + Dark Video Studio stage styling
│   └── app.js                    # API integration, job polling, charts & interactive workflows
├── tests/
│   └── test_platform.py          # Automated end-to-end verification suite
├── src/
│   ├── config.py                 # Centralized settings, logging, personas, styles & profiles
│   ├── database.py               # SQLite persistence (docs, chunks, jobs, leads, Q&A, settings)
│   ├── rag_engine.py             # Hybrid RAG (Dense + BM25), reranking, dedup & versioning
│   ├── llm_agent.py              # Persona analysis, intent detection, storyboard & grounding validator
│   ├── tts_engine.py             # Neural TTS (edge-tts) + audio amplitude/brightness features
│   └── video_generator.py        # Multi-style video renderer, intro/outro bumpers & FFmpeg validation
├── knowledge_base/               # Multi-Product Knowledge Bases (PulseCRM, FinFlow, SkillForge)
├── storage/                      # Persistent SQLite database (salesagent.db)
└── outputs/                      # Generated MP4 videos
```

---

## Future Enhancements (Bonus Interview Ideas)
- **Live Streaming Avatars & Phoneme Visemes:** Plug in HeyGen Streaming Avatar, Tavus, or Wav2Lip/viseme pipelines as an optional backend while keeping the exact same RAG + LLM core.
- **Voice Input (STT):** Add Whisper / Web Speech API so prospects can speak questions aloud.
- **CRM & Lead Sync:** Sync captured leads and demo engagement insights into HubSpot or Salesforce via webhooks.
