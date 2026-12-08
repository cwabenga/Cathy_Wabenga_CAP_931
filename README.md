# CAP 931: Multi-Agent Sales Intelligence Assistant Prototype

An official Per Scholas capstone project demonstrating a **4-stage, evidence-verified B2B sales intelligence pipeline** built with Python, Streamlit, LangChain, BeautifulSoup4, `pypdf`, and Groq-hosted OpenAI OSS models (`openai/gpt-oss-120b` and `openai/gpt-oss-20b`).

## Architecture & Key Features

* **Dual-Layer Guardrails & Security:**
  * **Pre-Flight B2B Scope Guardrail:** Validates delimited user inputs before execution to block off-topic or non-B2B prompts.
  * **SSRF-Protected Live Web Ingestion:** Validates URL schemes (`http`/`https`), blocks private/loopback/link-local IP ranges, enforces a 6-second timeout fallback, and assigns deterministic Source IDs (`[S01]`, `[S02]`, ...) to scraped target/competitor pages and optional `.pdf`/`.txt`/`.md` product sheets.
* **4-Stage Chained Multi-Agent Workflow (`src/cap_931/agents.py`):**
  1. **Stage 1 — Evidence Ingestion & Source Registry:** Retrieves target company pages, same-origin subpages, competitor pages, and uploaded product sheets into a timestamped evidence register.
  2. **Stage 2 — Structured Claim & Signal Extractor:** Auto-infers product category and extracts structured claims mapped strictly to retrieved `Source ID`s (`supported_fact` vs. `signal_hypothesis`).
  3. **Stage 3 — Deterministic Claim & Citation Verifier:** Programmatically filters out any claim lacking a valid, successfully retrieved `Source ID` so ungrounded statements never reach the executive brief.
  4. **Stage 4 — Executive One-Page Brief Synthesizer:** Produces a scannable, 5-section one-page account brief with inline `[S01]` citations, explicit `"No verified evidence retrieved"` fallbacks, and `.md` / `.json` exports.
* **Human-in-the-Loop Enhancements:**
  * **Keyword Alert Monitor:** Scans retrieved pages for user-defined trigger keywords and queues matches (`QUEUED_FOR_HUMAN_REVIEW`) with exact source provenance.
  * **5-Slide Discovery Pitch Deck Builder:** Converts the verified account brief into a structured 5-slide sales discovery deck.

## Empirical Evaluation (`results/cap931_evaluation.json`)

Evaluated across three configurations using `uv run python -m cap_931.evaluate`:

| Configuration | Guardrail Off-Topic Blocked | Word Count | Unique Source IDs Cited | All 5 Required Sections | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-Prompt Baseline (`openai/gpt-oss-20b`)** | `True` | 650 (verbose) | 0 | `False` | 12.11s |
| **Improved 4-Stage Pipeline (`openai/gpt-oss-20b`)** | `True` | 367 (one-pager) | 4 (`[S01]`–`[S05]`) | `True` | 9.11s |
| **Improved 4-Stage Pipeline (`openai/gpt-oss-120b`)** | `True` | 339 (one-pager) | Strict filtering | `True` | 11.72s |

## Setup, Testing & Execution

1. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```bash
   cp .env.example .env
   # Set GROQ_API_KEY=your_groq_api_key_here
   ```
3. **Run unit tests and evaluation benchmark:**
   ```bash
   uv run pytest -v
   uv run python -m cap_931.evaluate
   ```
4. **Launch the Streamlit application:**
   ```bash
   uv run streamlit run app.py
   ```

## Verification Screenshots

UI verification screenshots covering input configuration, the 5-section cited One-Page Account Brief, Stage 1–3 Sources & Deterministic Claim Verification tables, and Keyword Alert Monitoring are stored in [`screenshots/`](screenshots/).
