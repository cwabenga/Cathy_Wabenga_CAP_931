"""
CAP 931: Streamlit Frontend for Multi-Agent B2B Sales Intelligence Assistant
"""

import json
import streamlit as st
from cap_931.agents import (
    check_scope_guardrail,
    generate_sales_pitch_deck,
    parse_uploaded_document,
    run_multi_agent_pipeline,
    validate_url,
)

st.set_page_config(page_title="CAP 931 | B2B Sales Intelligence Assistant", page_icon="📊", layout="wide")
st.title("📊 B2B Sales Intelligence Multi-Agent Assistant")
st.caption("Research -> Analyze -> Verify Source IDs -> Deliver One-Page Account Brief")

if "cap931_result" not in st.session_state:
    st.session_state.cap931_result = None
if "cap931_deck" not in st.session_state:
    st.session_state.cap931_deck = None

with st.sidebar:
    st.header("1. Six Required Sales Inputs")
    with st.form("sales_research_form"):
        product_name = st.text_input("01. Product Name *", value="CloudPulse Data Optimizer")
        company_url = st.text_input("02. Target Company URL *", value="https://databricks.com")
        product_category = st.text_input(
            "03. Product Category (leave blank to auto-infer)",
            value="Cloud Data Platform Cost Optimization",
        )
        competitors_raw = st.text_area(
            "04. Competitor URLs (one per line)",
            value="https://snowflake.com",
            height=80,
        )
        value_prop = st.text_area(
            "05. Value Proposition *",
            value="Reduces cloud data warehouse query spend by up to 40% with automated workload tuning.",
            height=80,
        )
        target_customer = st.text_input(
            "06. Target Customer / Persona *",
            value="VP of Data Engineering",
        )

        st.divider()
        st.subheader("2. Optional Product Sheet & Keyword Alerts")
        uploaded_doc = st.file_uploader("Upload Product Overview (.pdf, .txt, .md)", type=["pdf", "txt", "md"])
        alert_keywords_raw = st.text_input("Alert Trigger Keywords (comma-separated)", value="AI, data, cloud, lakehouse, security")
        recipient_email = st.text_input("Alert Recipient Email (human review)", value="sales-rep@example.com")
        model_choice = st.selectbox("Groq Model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], index=0)

        submitted = st.form_submit_button("Generate Verified Account Brief", type="primary", use_container_width=True)

if submitted:
    competitor_list = [u.strip() for u in competitors_raw.splitlines() if u.strip()]
    if not all([product_name.strip(), company_url.strip(), value_prop.strip(), target_customer.strip()]):
        st.error("Please fill in Product Name, Target Company URL, Value Proposition, and Target Customer.")
    elif not validate_url(company_url):
        st.error("Invalid or blocked Target Company URL. Enter a public http:// or https:// URL.")
    elif any(not validate_url(u) for u in competitor_list):
        st.error("One or more Competitor URLs are invalid or blocked. Use public http:// or https:// URLs.")
    else:
        with st.status("Running 4-stage B2B sales intelligence pipeline...", expanded=True) as status:
            st.write("Checking B2B sales scope guardrail...")
            is_valid, reason = check_scope_guardrail(product_name, value_prop, model_name=model_choice)
            if not is_valid:
                status.update(label="Request blocked by B2B scope guardrail", state="error")
                st.warning(f"Scope Guardrail Notice: {reason}")
            else:
                st.write("Stage 1: Retrieving live web evidence & parsing optional product document...")
                doc_text = parse_uploaded_document(uploaded_doc)
                keywords = [k.strip() for k in alert_keywords_raw.split(",") if k.strip()]
                st.write("Stages 2–4: Extracting claims, verifying source_ids, and writing One-Page Brief...")
                res = run_multi_agent_pipeline(
                    product_name=product_name.strip(),
                    company_url=company_url.strip(),
                    product_category=product_category.strip(),
                    competitor_urls=competitor_list,
                    value_prop=value_prop.strip(),
                    target_customer=target_customer.strip(),
                    product_doc_text=doc_text,
                    alert_keywords=keywords,
                    recipient_email=recipient_email.strip(),
                    model_name=model_choice,
                )
                st.session_state.cap931_result = res
                st.session_state.cap931_deck = None
                status.update(label="Verified One-Page Account Brief ready!", state="complete")

if st.session_state.cap931_result:
    res = st.session_state.cap931_result
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📄 One-Page Account Brief",
            "🔍 Sources & Claim Verification",
            "🎯 5-Slide Pitch Deck",
            "🔔 Keyword Alert Monitor",
        ]
    )

    with tab1:
        st.markdown(res["one_page_brief"])

    with tab2:
        st.subheader("Stage 1: Retrieved Evidence Register")
        st.dataframe(
            [
                {
                    "Source ID": s["source_id"],
                    "Role": s["role"],
                    "Status": s["status"],
                    "Title": s["title"],
                    "URL": s["url"],
                    "Retrieved (UTC)": s["retrieved_at"],
                }
                for s in res["stage_1_sources"]
            ],
            use_container_width=True,
        )
        st.subheader("Stage 3: Deterministic Claim Verification")
        st.dataframe(res["stage_3_verified_claims"], use_container_width=True)

    with tab3:
        if st.button("Build 5-Slide Sales Meeting Deck"):
            with st.spinner("Generating 5-slide discovery outline..."):
                st.session_state.cap931_deck = generate_sales_pitch_deck(
                    res["one_page_brief"],
                    res["inputs"]["product_name"],
                    res["inputs"]["target_customer"],
                    model_name=res["model_used"],
                )
        if st.session_state.cap931_deck:
            st.markdown(st.session_state.cap931_deck)
        else:
            st.info("Click 'Build 5-Slide Sales Meeting Deck' to convert your verified brief into a discovery presentation.")

    with tab4:
        alerts = res["optional_keyword_alerts"]
        st.write(f"**Alert Status:** `{alerts['alert_status']}` | **Recipient:** `{alerts['recipient_email']}`")
        if alerts["matches_found"]:
            st.success(f"Matched {len(alerts['matches_found'])} trigger keyword(s) across retrieved pages (queued for human review).")
            st.dataframe(alerts["matches_found"], use_container_width=True)
        else:
            st.info("No monitored keywords matched in the currently retrieved pages.")

    # Export buttons placed cleanly OUTSIDE st.form
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="⬇️ Download One-Page Account Brief (.md)",
            data=res["one_page_brief"],
            file_name="cap931_account_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="⬇️ Download Full Evidence & Verification Log (.json)",
            data=json.dumps(res, indent=2),
            file_name="cap931_evidence_log.json",
            mime="application/json",
            use_container_width=True,
        )
