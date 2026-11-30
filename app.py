import streamlit as st
from cap_931.agents import (
	validate_url,
	parse_uploaded_document,
	check_scope_guardrail,
	run_multi_agent_pipeline,
	generate_sales_pitch_deck,
)

st.set_page_config(page_title="CAP 931 | Multi-Agent Sales Assistant", page_icon="💼", layout="wide")

st.title("💼 B2B Sales Intelligence Multi-Agent Prototype")
st.caption("CAP 931 Capstone — Powered by a 3-Agent LLM Pipeline, Live Web Scraping & Keyword Alerts")

with st.sidebar:
	st.header("1. Target Account & Product Inputs")
	product_name = st.text_input("Product Name *", placeholder="e.g., CloudPulse Data Warehouse")
	company_url = st.text_input("Target Company URL *", placeholder="https://snowflake.com")
	product_category = st.text_input("Product Category (Optional — AI auto-infers)", placeholder="e.g., Cloud Data Platform")
	competitors_raw = st.text_area(
		"Competitor URLs (one per line) *",
		placeholder="https://databricks.com\nhttps://google.com",
		height=90,
	)
	value_prop = st.text_area(
		"Value Proposition *",
		placeholder="Cuts enterprise analytics query costs by 45% with zero-maintenance auto-scaling.",
		height=80,
	)
	target_customer = st.text_input("Target Customer / Persona *", placeholder="e.g., Sarah Jenkins, VP of Data Engineering")

	st.divider()
	st.header("2. Optional Enhancements")
	uploaded_doc = st.file_uploader("Upload Product Overview Sheet (.pdf or .txt)", type=["pdf", "txt", "md"])
	alert_keywords_raw = st.text_input(
		"Email Alert Trigger Keywords (comma-separated)",
		value="AI, cloud, data, partnership, security",
	)
	alert_email = st.text_input("Alert Recipient Email", placeholder="sales-rep@company.com")

	generate_btn = st.button("🚀 Generate Account One-Pager", type="primary", use_container_width=True)

if generate_btn:
	competitor_urls = [line.strip() for line in competitors_raw.splitlines() if line.strip()]
	alert_keywords = [k.strip() for k in alert_keywords_raw.split(",") if k.strip()]

	if not (product_name and company_url and competitor_urls and value_prop and target_customer):
		st.error("Please fill in all required fields marked with *.")
	elif not validate_url(company_url):
		st.error("Please enter a valid Target Company URL starting with http:// or https://.")
	else:
		with st.spinner("Validating B2B sales scope..."):
			is_valid, guard_msg = check_scope_guardrail(product_name, value_prop)

		if not is_valid:
			st.warning(f"Scope Guardrail Triggered: This agent only handles B2B sales account research. ({guard_msg})")
		else:
			doc_text = parse_uploaded_document(uploaded_doc)
			with st.spinner("Running 3-Agent Research, Strategy & One-Pager Pipeline..."):
				results = run_multi_agent_pipeline(
					product_name=product_name,
					company_url=company_url,
					product_category=product_category,
					competitor_urls=competitor_urls,
					value_prop=value_prop,
					target_customer=target_customer,
					product_doc_text=doc_text,
					alert_keywords=alert_keywords,
				)
			st.session_state["results"] = results
			st.session_state["meta"] = {
				"product_name": product_name,
				"target_customer": target_customer,
				"alert_email": alert_email,
			}

if "results" in st.session_state:
	res = st.session_state["results"]
	meta = st.session_state["meta"]

	st.success(f"Account Brief Generated! (Target Scrape Status: {res['company_status']})")

	if res["triggered_alerts"]:
		recipient = meta["alert_email"] or "assigned-rep@company.com"
		st.info(
			f"🔔 **Keyword Alert System Triggered:** Matched keywords `{', '.join(res['triggered_alerts'])}` "
			f"on target/competitor pages. Automated email alert queued for **{recipient}**."
		)

	tab1, tab2, tab3 = st.tabs(["📄 Executive One-Pager", "🧠 Multi-Agent Trace", "📊 5-Slide Pitch Deck"])

	with tab1:
		st.markdown(res["one_pager"])
		st.download_button(
			label="⬇️ Download One-Pager (.md)",
			data=res["one_pager"],
			file_name="Sales_Account_One_Pager.md",
			mime="text/markdown",
		)

	with tab2:
		st.subheader("Agent 1: Account & Product Intelligence Extractor")
		st.markdown(res["agent1_notes"])
		st.divider()
		st.subheader("Agent 2: Competitive & Strategy Analyst")
		st.markdown(res["agent2_analysis"])

	with tab3:
		st.write("Generate a tailored 5-slide meeting deck outline from your One-Pager:")
		if st.button("✨ Build 5-Slide Sales Meeting Deck"):
			with st.spinner("Synthesizing meeting slides..."):
				deck = generate_sales_pitch_deck(res["one_pager"], meta["target_customer"], meta["product_name"])
				st.session_state["deck"] = deck
		if "deck" in st.session_state:
			st.markdown(st.session_state["deck"])
