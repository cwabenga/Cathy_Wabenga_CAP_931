from cap_931.agents import validate_url, verify_claims, scan_keyword_alerts


def test_url_validation_and_ssrf_blocking():
    assert validate_url("https://snowflake.com") is True
    assert validate_url("ftp://example.com") is False
    assert validate_url("not-a-url") is False
    assert validate_url("http://localhost:8501") is False
    assert validate_url("http://127.0.0") is False
    assert validate_url("http://192.168.1.1") is False


def test_deterministic_claim_verification():
    sources = [
        {"source_id": "S01", "status": "Success", "url": "https://example.com", "title": "Home", "excerpt": "Cloud AI"},
        {"source_id": "S02", "status": "Unavailable (HTTPError)", "url": "https://example.com", "title": "404", "excerpt": ""},
    ]
    claims = [
        {"claim": "Company highlights Cloud AI.", "source_ids": ["S01"], "claim_type": "supported_fact"},
        {"claim": "Company signed $50M contract.", "source_ids": ["S02", "S99"], "claim_type": "supported_fact"},
    ]
    verified = verify_claims(claims, sources)
    assert verified[0]["verification_status"] == "accepted"
    assert verified[1]["verification_status"] == "needs_review"


def test_keyword_alert_scanner():
    sources = [
        {"source_id": "S01", "status": "Success", "url": "https://example.com", "title": "AI Cloud", "excerpt": "New lakehouse release"}
    ]
    res = scan_keyword_alerts(sources, ["lakehouse", "blockchain"], "rep@example.com")
    assert res["alert_status"] == "QUEUED_FOR_HUMAN_REVIEW"
    assert len(res["matches_found"]) == 1
    assert res["matches_found"][0]["keyword"] == "lakehouse"
