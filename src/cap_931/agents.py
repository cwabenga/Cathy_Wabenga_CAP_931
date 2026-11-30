import os
import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pypdf import PdfReader

load_dotenv()


def get_llm(temperature: float = 0.2) -> ChatGroq:
	"""Initialize the Groq LLM client with API key validation."""
	api_key = os.getenv("GROQ_API_KEY")
	if not api_key:
		raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")
	return ChatGroq(model="openai/gpt-oss-20b", temperature=temperature)


def validate_url(url: str) -> bool:
	"""Validate that a string is a well-formed HTTP/HTTPS URL."""
	try:
		parsed = urlparse(url.strip())
		return parsed.scheme in ("http", "https") and bool(parsed.netloc)
	except Exception:
		return False


def scrape_webpage(url: str, max_chars: int = 3500) -> dict:
	"""Fetch and parse clean text, page title, and outbound article links from a URL."""
	clean_url = url.strip()
	if not validate_url(clean_url):
		return {
			"url": clean_url,
			"title": "Invalid URL",
			"content": "",
			"links": [],
			"status": "Invalid URL format",
		}

	headers = {
		"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) SalesResearchBot/1.0"
	}
	try:
		resp = requests.get(clean_url, headers=headers, timeout=4)
		resp.raise_for_status()
		soup = BeautifulSoup(resp.text, "html.parser")

		title = (
			soup.title.string.strip()
			if soup.title and soup.title.string
			else urlparse(clean_url).netloc
		)

		for tag in soup(["script", "style", "noscript", "svg"]):
			tag.decompose()

		text = re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()

		links = []
		for a_tag in soup.find_all("a", href=True):
			href = a_tag["href"].strip()
			anchor = re.sub(r"\s+", " ", a_tag.get_text()).strip()
			if (
				href.startswith("http")
				and len(anchor) > 12
				and href not in [link["url"] for link in links]
			):
				links.append({"title": anchor[:80], "url": href})
			if len(links) >= 5:
				break

		return {
			"url": clean_url,
			"domain": urlparse(clean_url).netloc,
			"title": title,
			"content": text[:max_chars],
			"links": links,
			"status": "Success",
		}
	except Exception as exc:
		return {
			"url": clean_url,
			"domain": urlparse(clean_url).netloc,
			"title": "Unavailable",
			"content": (
				f"Live scrape fallback note: Could not directly fetch {clean_url} "
				f"({exc}). Rely on domain context."
			),
			"links": [],
			"status": f"Fallback ({type(exc).__name__})",
		}


def parse_uploaded_document(uploaded_file) -> str:
	"""Extract text from an optional uploaded .pdf or .txt product overview sheet."""
	if uploaded_file is None:
		return "No product overview document uploaded."

	filename = uploaded_file.name.lower()
	if filename.endswith(".pdf"):
		reader = PdfReader(uploaded_file)
		pages_text = [page.extract_text() or "" for page in reader.pages]
		return re.sub(r"\s+", " ", " ".join(pages_text)).strip()[:3000]
	if filename.endswith((".txt", ".md")):
		return uploaded_file.read().decode("utf-8", errors="ignore").strip()[:3000]
	return "Unsupported file format."


def check_scope_guardrail(product_name: str, value_prop: str) -> tuple[bool, str]:
	"""Enforce strict B2B sales-research scope using delimited LLM verification."""
	llm = get_llm(temperature=0.0)
	guard_prompt = ChatPromptTemplate.from_messages(
		[
			(
				"system",
				"You are a strict input scope validator for a B2B Sales Assistant Agent. "
				"Determine whether the user's delimited inputs represent a legitimate business product/service "
				"for B2B sales account research. Refuse casual chit-chat, homework questions, creative writing, "
				"or unrelated requests. Reply strictly with 'VALID' or 'INVALID: <short reason>'.",
			),
			("human", "<<<PRODUCT>>>\n{product}\n<<<VALUE_PROP>>>\n{vp}"),
		]
	)
	result = (guard_prompt | llm | StrOutputParser()).invoke(
		{"product": product_name, "vp": value_prop}
	).strip()
	if result.startswith("VALID"):
		return True, "Valid B2B sales research request."
	return False, result.replace("INVALID:", "").strip()


def run_multi_agent_pipeline(
	product_name: str,
	company_url: str,
	product_category: str,
	competitor_urls: list[str],
	value_prop: str,
	target_customer: str,
	product_doc_text: str,
	alert_keywords: list[str],
) -> dict:
	"""Execute the 3-Agent Sales Intelligence Chain + Optional Keyword Alert Scanner."""
	llm = get_llm(temperature=0.2)

	company_data = scrape_webpage(company_url)
	competitor_data = [
		scrape_webpage(url, max_chars=1800) for url in competitor_urls if url.strip()
	]

	competitor_summary_input = "\n".join(
		f"- {competitor['url']} ({competitor['title']}): {competitor['content'][:900]}"
		for competitor in competitor_data
	) or "No competitor URLs provided."

	links_formatted = "\n".join(
		f"- [{link['title']}]({link['url']})"
		for link in company_data.get("links", [])
	) or f"- [{company_data['title']}]({company_data['url']})"

	# AGENT 1: Account & Product Context Extractor
	agent1_prompt = ChatPromptTemplate.from_messages(
		[
			(
				"system",
				"You are Agent 1 (Account & Product Intelligence Extractor). Strictly analyze ONLY the delimited "
				"B2B sales data below. Infer the exact Product Category if not specified, summarize the target "
				"account's strategic priorities, identify any leadership names/titles, and extract key product differentiators.",
			),
			(
				"human",
				"<<<SALES_INPUTS>>>\n"
				"Product: {product_name}\nProvided Category: {category}\nValue Prop: {value_prop}\n"
				"Target Contact: {target_customer}\nUploaded Product Sheet: {doc_text}\n"
				"<<<TARGET_COMPANY_WEB_DATA>>>\nURL: {company_url}\nTitle: {company_title}\nContent: {company_content}\n"
				"<<<COMPETITOR_WEB_DATA>>>\n{competitor_data}",
			),
		]
	)
	agent1_notes = (agent1_prompt | llm | StrOutputParser()).invoke(
		{
			"product_name": product_name,
			"category": product_category or "Auto-detect from product & value proposition",
			"value_prop": value_prop,
			"target_customer": target_customer,
			"doc_text": product_doc_text,
			"company_url": company_data["url"],
			"company_title": company_data["title"],
			"company_content": company_data["content"],
			"competitor_data": competitor_summary_input,
		}
	)

	# AGENT 2: Competitive Positioning & Strategy Analyst
	agent2_prompt = ChatPromptTemplate.from_messages(
		[
			(
				"system",
				"You are Agent 2 (B2B Competitive & Strategy Analyst). Using Agent 1's intelligence brief, "
				"analyze how the target company's strategy aligns with our product, highlight competitive threats "
				"or mentions involving the listed competitors, and note any public/financial report or hiring signals.",
			),
			("human", "<<<AGENT_1_BRIEF>>>\n{notes}\n<<<TARGET_CONTACT>>>\n{target_customer}"),
		]
	)
	agent2_analysis = (agent2_prompt | llm | StrOutputParser()).invoke(
		{"notes": agent1_notes, "target_customer": target_customer}
	)

	# AGENT 3: Executive Sales One-Pager Writer
	agent3_prompt = ChatPromptTemplate.from_messages(
		[
			(
				"system",
				"You are Agent 3 (Executive Sales One-Pager Writer). Produce a crisp, scannable ONE-PAGE "
				"Account Intelligence Brief for a sales representative preparing to pitch {target_customer}. "
				"Use these exact headings:\n"
				"## Executive Account Brief: {company_domain}\n"
				"### 1. Target Account & Product Fit\n"
				"### 2. Company Strategy & Public/10-K Signals\n"
				"### 3. Competitor Landscape & Differentiation\n"
				"### 4. Key Leadership & Outreach Angle for {target_customer}\n"
				"### 5. Verified Source & Article Links\n"
				"Keep the entire one-pager under 450 words so it fits cleanly on a single page.",
			),
			(
				"human",
				"<<<STRATEGIC_ANALYSIS>>>\n{analysis}\n<<<EXTRACTED_NOTES>>>\n{notes}\n<<<VERIFIED_LINKS>>>\n{links}",
			),
		]
	)
	one_pager = (agent3_prompt | llm | StrOutputParser()).invoke(
		{
			"target_customer": target_customer,
			"company_domain": company_data.get("domain", company_url),
			"analysis": agent2_analysis,
			"notes": agent1_notes,
			"links": links_formatted,
		}
	)

	# OPTIONAL ENHANCEMENT 1: Keyword Alert Scanner
	combined_corpus = f"{company_data['content']} {competitor_summary_input}".lower()
	triggered_alerts = []
	for keyword in alert_keywords:
		clean_keyword = keyword.strip()
		if clean_keyword and clean_keyword.lower() in combined_corpus:
			triggered_alerts.append(clean_keyword)

	return {
		"company_status": company_data["status"],
		"agent1_notes": agent1_notes,
		"agent2_analysis": agent2_analysis,
		"one_pager": one_pager,
		"triggered_alerts": triggered_alerts,
	}


def generate_sales_pitch_deck(
	one_pager: str, target_customer: str, product_name: str
) -> str:
	"""Generate a 5-slide executive meeting deck outline from the one-pager."""
	llm = get_llm(temperature=0.3)
	deck_prompt = ChatPromptTemplate.from_messages(
		[
			(
				"system",
				"You are a Sales Enablement Strategist. Transform the provided One-Page Account Brief into a "
				"concise 5-slide executive meeting deck outline for {target_customer}, focused on {product_name}. "
				"For each slide, provide a clear title and 3-5 concise bullets. Keep claims grounded in the brief, "
				"and label unknowns rather than inventing facts.",
			),
			("human", "<<<ACCOUNT_BRIEF>>>\n{one_pager}"),
		]
	)
	return (deck_prompt | llm | StrOutputParser()).invoke(
		{
			"one_pager": one_pager,
			"target_customer": target_customer,
			"product_name": product_name,
		}
	)
