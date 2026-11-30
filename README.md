 # CAP 931: Multi-Agent Sales Assistant Prototype

An official Per Scholas capstone project demonstrating a 3-agent B2B sales intelligence pipeline built with Python, Streamlit, LangChain, BeautifulSoup4, and Groq-hosted Large Language Models.

## Key Features Implemented

* **Strict B2B Scope Guardrail:** Pre-flight LLM validation blocks non-sales or off-topic requests using delimited inputs.
* **Live Web Scraping & Document Ingestion:** Extracts clean company/competitor intelligence via `requests` and `BeautifulSoup4` (with a 4-second timeout fallback) and parses optional `.pdf` / `.txt` product sheets via `pypdf`.
* **3-Agent Chained Workflow:**
  1. **Agent 1 (Account & Product Intelligence Extractor):** Auto-infers product category and extracts company priorities and leadership mentions.
  2. **Agent 2 (Competitive & Strategy Analyst):** Maps value propositions against competitor gaps and public/hiring signals.
  3. **Agent 3 (Executive Sales One-Pager Writer):** Synthesizes a scannable one-page account brief with verified links and Markdown download.
* **Optional Enhancements:** Automated **Keyword Email Alert Scanner** and one-click **5-Slide Sales Meeting Pitch Deck Generator**.

## Setup & Execution Instructions

1. **Sync project dependencies:**
	```bash
	uv sync
	```

2. **Configure environment variables:**
	Create a `.env` file in the project root with your Groq API key:
	```env
	GROQ_API_KEY=your_groq_api_key_here
	```

3. **Launch the Streamlit prototype:**
	```bash
	uv run streamlit run app.py
	```
