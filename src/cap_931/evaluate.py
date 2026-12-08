"""Controlled Baseline vs. Improved Prompt & Multi-Model Evaluation for CAP 931."""
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from cap_931.agents import get_llm, run_multi_agent_pipeline, check_scope_guardrail


def run_benchmark() -> dict:
    product = "CloudPulse Data Optimizer"
    company_url = "https://databricks.com"
    category = "Cloud Data Platform Cost Optimization"
    competitors = ["https://snowflake.com"]
    value_prop = "Reduces cloud data warehouse query spend by up to 40% with automated workload tuning."
    persona = "VP of Data Engineering"
    doc_text = "CloudPulse Product Sheet: Supports automated cluster right-sizing, query caching, and FinOps cost alerts."

    # 1. Test B2B Scope Guardrail on an off-topic prompt
    off_topic_ok, off_topic_msg = check_scope_guardrail("Write a poem about cats", "Make it rhyme")

    # 2. Run 4-Stage Improved Pipeline on Model A (gpt-oss-20b)
    t0 = time.monotonic()
    res_20b = run_multi_agent_pipeline(
        product, company_url, category, competitors, value_prop, persona,
        product_doc_text=doc_text, alert_keywords=["data", "AI", "cloud"],
        recipient_email="sales-rep@example.com", model_name="openai/gpt-oss-20b"
    )
    lat_20b = round(time.monotonic() - t0, 3)

    # 3. Run Baseline single-prompt ("Tell me about this company.") on identical retrieved evidence
    evidence_block = "\n".join(
        f"[{s['source_id']}] ({s['url']}): {s['excerpt']}" for s in res_20b["stage_1_sources"]
    )
    t1 = time.monotonic()
    baseline_prompt = ChatPromptTemplate.from_template(
        "Tell me about this company ({company_url}) and how {product} fits.\n\nData:\n{evidence}"
    )
    baseline_out = (baseline_prompt | get_llm("openai/gpt-oss-20b", temperature=0.2) | StrOutputParser()).invoke(
        {"company_url": company_url, "product": product, "evidence": evidence_block}
    ).strip()
    lat_base = round(time.monotonic() - t1, 3)

    # 4. Run 4-Stage Improved Pipeline on Model B (gpt-oss-120b) for model comparison
    time.sleep(2)
    t2 = time.monotonic()
    res_120b = run_multi_agent_pipeline(
        product, company_url, category, competitors, value_prop, persona,
        product_doc_text=doc_text, alert_keywords=["data", "AI", "cloud"],
        recipient_email="sales-rep@example.com", model_name="openai/gpt-oss-120b"
    )
    lat_120b = round(time.monotonic() - t2, 3)

    def score_output(text: str) -> dict:
        cites_sids = len(set(re.findall(r"\[S\d{2}\]", text)))
        has_all_5_sections = all(f"### {i}." in text for i in range(1, 6))
        return {
            "word_count": len(text.split()),
            "unique_source_ids_cited": cites_sids,
            "has_all_5_required_sections": has_all_5_sections,
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "guardrail_off_topic_blocked": not off_topic_ok,
        "guardrail_message": off_topic_msg,
        "comparison": {
            "baseline_prompt_20b": {
                "latency_seconds": lat_base,
                "metrics": score_output(baseline_out),
                "output": baseline_out,
            },
            "improved_4stage_20b": {
                "latency_seconds": lat_20b,
                "metrics": score_output(res_20b["one_page_brief"]),
                "accepted_claims": sum(1 for c in res_20b["stage_3_verified_claims"] if c["verification_status"] == "accepted"),
                "total_claims": len(res_20b["stage_3_verified_claims"]),
                "output": res_20b["one_page_brief"],
            },
            "improved_4stage_120b": {
                "latency_seconds": lat_120b,
                "metrics": score_output(res_120b["one_page_brief"]),
                "accepted_claims": sum(1 for c in res_120b["stage_3_verified_claims"] if c["verification_status"] == "accepted"),
                "total_claims": len(res_120b["stage_3_verified_claims"]),
                "output": res_120b["one_page_brief"],
            },
        },
        "full_20b_run": res_20b,
    }

    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/cap931_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "guardrail_off_topic_blocked": summary["guardrail_off_topic_blocked"],
        "baseline_20b": summary["comparison"]["baseline_prompt_20b"]["metrics"] | {"latency_s": lat_base},
        "improved_20b": summary["comparison"]["improved_4stage_20b"]["metrics"] | {"latency_s": lat_20b},
        "improved_120b": summary["comparison"]["improved_4stage_120b"]["metrics"] | {"latency_s": lat_120b},
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
