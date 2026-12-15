"""Automated End-to-End Platform Verification Suite for SalesAgent AI.

Run against the live FastAPI server (http://127.0.0.1:8000):
    python tests/test_platform.py
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.llm_agent import analyze_buyer_persona

BASE_URL = os.getenv("SALESAGENT_URL", "http://127.0.0.1:8080")


def http_json(method: str, path: str, payload: dict | None = None, timeout: int = 45) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="ignore")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, {"detail": raw}


def http_multipart_upload(product_key: str, filename: str, content_bytes: bytes) -> tuple[int, dict]:
    boundary = f"----SalesAgentBoundary{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"product_key\"\r\n\r\n{product_key}\r\n".encode("utf-8"),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n".encode("utf-8"),
        content_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{BASE_URL}/api/kb/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="ignore")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, {"detail": raw}


def test_core_routes_and_security() -> None:
    with urllib.request.urlopen(f"{BASE_URL}/", timeout=15) as r:
        html = r.read().decode("utf-8")
        assert r.status == 200 and "SalesAgent AI" in html

    with urllib.request.urlopen(f"{BASE_URL}/docs", timeout=15) as r:
        assert r.status == 200 and "Swagger UI" in r.read().decode("utf-8")

    st, cfg = http_json("GET", "/api/config")
    assert st == 200
    keys = [p["key"] for p in cfg["products"]]
    assert keys == ["pulsecrm_ai", "finflow_ai", "skillforge_ai"], keys
    assert "ai_presenter" in cfg["presentation_styles"]
    assert "AQ." not in json.dumps(cfg) and "GEMINI_API_KEY" not in json.dumps(cfg)

    st_s, settings_res = http_json("GET", "/api/settings")
    assert st_s == 200 and settings_res["security"]["keys_exposed_to_frontend"] is False
    print("[PASS] 1. Core routes, Swagger /docs & API secret protection")


def test_product_isolation_and_hybrid_rag() -> None:
    st_f, fin = http_json("POST", "/api/kb/search", {"product_key": "finflow_ai", "query": "3-way PO matching", "top_k": 3})
    assert st_f == 200 and fin["has_relevant_evidence"] is True
    assert any("3-Way PO Matching" in r["text"] for r in fin["results"])

    st_p, crm = http_json("POST", "/api/kb/search", {"product_key": "pulsecrm_ai", "query": "3-way PO matching", "top_k": 3})
    assert st_p == 200
    assert not any("FinFlow AI" in r["text"] for r in crm["results"]), "Cross-product leakage detected!"
    print("[PASS] 2. Product-isolated Hybrid RAG (Dense + BM25 + Reranking)")


def test_upload_dedup_versioning_and_delete() -> None:
    # Reject invalid extension
    st_bad, _ = http_multipart_upload("pulsecrm_ai", "malware.exe", b"MZ-invalid")
    assert st_bad == 400, f"Expected 400 for .exe upload, got {st_bad}"

    sample_v1 = b"# QuantumSync Add-On\nQuantumSync provides instant webhook streaming at $15 per seat."
    st1, r1 = http_multipart_upload("pulsecrm_ai", "test_quantumsync.md", sample_v1)
    assert st1 == 200 and r1["duplicate"] is False and r1["version"] == "1.0", r1
    doc_id = r1["document"]["id"]

    # Duplicate upload detection (same SHA-256)
    st2, r2 = http_multipart_upload("pulsecrm_ai", "test_quantumsync_copy.md", sample_v1)
    assert st2 == 200 and r2["duplicate"] is True, r2

    # Version bump on updated content
    sample_v2 = b"# QuantumSync Add-On\nQuantumSync v2 provides real-time Kafka + webhook streaming at $19 per seat."
    st3, r3 = http_multipart_upload("pulsecrm_ai", "test_quantumsync.md", sample_v2)
    assert st3 == 200 and r3["duplicate"] is False and r3["version"] == "2.0", r3

    # Verify updated text is searchable
    st_q, q_res = http_json("POST", "/api/kb/search", {"product_key": "pulsecrm_ai", "query": "Kafka webhook streaming", "top_k": 2})
    assert st_q == 200 and any("test_quantumsync.md" in x["source"] for x in q_res["results"])

    # Clean up test document
    st_d, d_res = http_json("DELETE", f"/api/kb/documents/{doc_id}")
    assert st_d == 200 and d_res["deleted"]["filename"] == "test_quantumsync.md"
    print("[PASS] 3. Upload validation, SHA-256 deduplication, versioning & deletion")


def test_grounded_qa_and_strict_abstention() -> None:
    # Documented pricing query
    st1, qa1 = http_json(
        "POST",
        "/api/qa",
        {"product_key": "pulsecrm_ai", "question": "What are your pricing plans?", "render_video": False},
    )
    assert st1 == 200 and qa1["grounded"] is True and qa1["detected_intent"] == "Pricing", qa1
    assert len(qa1["sources"]) > 0 and qa1["mode"] != "strict_abstention"

    # Undocumented nonsensical query -> must abstain safely without fabricating prices
    st2, qa2 = http_json(
        "POST",
        "/api/qa",
        {"product_key": "skillforge_ai", "question": "What is the submarine nuclear reactor warranty fee?", "render_video": False},
    )
    assert st2 == 200 and qa2["grounded"] is False and qa2["mode"] == "strict_abstention", qa2
    print("[PASS] 4. Grounded pricing Q&A + strict abstention on undocumented queries")


def test_persona_differentiation() -> None:
    cfo = analyze_buyer_persona("CFO", "FinTech", "Acme")
    cto = analyze_buyer_persona("CTO", "FinTech", "Acme")
    assert "ROI" in cfo["focus"] and "API" in cto["focus"]
    assert cfo["focus"] != cto["focus"]
    print("[PASS] 5. Persona intelligence differentiation (CFO vs CTO)")


def test_leads_crm_overview_and_analytics() -> None:
    st_c, created = http_json(
        "POST",
        "/api/leads",
        {
            "name": "Test Buyer",
            "company": "TestCorp",
            "email": "buyer@testcorp.example",
            "designation": "CFO",
            "product_id": "finflow_ai",
        },
    )
    assert st_c == 200
    lead_id = created["lead"]["id"]

    # Link a live Q&A interaction to this lead
    st_qa, _ = http_json(
        "POST",
        "/api/qa",
        {
            "product_key": "finflow_ai",
            "question": "What are your pricing plans?",
            "render_video": False,
            "lead_id": lead_id,
        },
    )
    assert st_qa == 200

    st_det, det = http_json("GET", f"/api/leads/{lead_id}")
    assert st_det == 200 and len(det["lead"]["questions"]) >= 1
    assert det["lead"]["interest_is_ai_estimated"] == 1

    # Manual salesperson review flips interest_is_ai_estimated to 0
    st_up, up = http_json("PATCH", f"/api/leads/{lead_id}", {"interest_level": "High", "follow_up_status": "Contacted"})
    assert st_up == 200 and up["lead"]["interest_is_ai_estimated"] == 0

    st_ov, ov = http_json("GET", "/api/overview")
    assert st_ov == 200 and ov["kpis"]["total_documents"] >= 6
    st_an, an = http_json("GET", "/api/analytics")
    assert st_an == 200 and an["summary"]["total_questions"] >= 1

    st_del, _ = http_json("DELETE", f"/api/leads/{lead_id}")
    assert st_del == 200
    print("[PASS] 6. Leads CRM lifecycle, AI-estimated interest & real Overview/Analytics")


def test_storyboard_and_persistent_video_render() -> None:
    st_sb, sb = http_json(
        "POST",
        "/api/storyboard",
        {
            "product_key": "pulsecrm_ai",
            "persona": "VP of Sales",
            "industry": "B2B SaaS",
            "company_name": "TestCorp",
            "topic": "AI Lead Scoring",
            "num_scenes": 2,
            "presentation_style": "ai_presenter",
        },
    )
    assert st_sb == 200 and len(sb["scenes"]) == 2

    st_reg, reg = http_json(
        "POST",
        "/api/storyboard/regenerate-scene",
        {
            "product_key": "pulsecrm_ai",
            "scene_number": 1,
            "persona": "VP of Sales",
            "topic": "AI Lead Scoring",
            "instruction": "Focus on conversion rate",
        },
    )
    assert st_reg == 200 and reg["scene"]["slide_title"]

    st_rv, rv = http_json(
        "POST",
        "/api/render-video",
        {
            "product_key": "pulsecrm_ai",
            "title": sb["title"],
            "target_persona": "VP of Sales",
            "industry": "B2B SaaS",
            "company_name": "TestCorp",
            "presentation_style": "ai_presenter",
            "voice": "en-US-GuyNeural",
            "presenter_gender": "male",
            "include_intro_outro": True,
            "include_captions": True,
            "scenes": sb["scenes"],
        },
        timeout=30,
    )
    assert st_rv == 200 and rv["status"] == "queued"
    job_id = rv["job_id"]

    job = None
    deadline = time.time() + 180
    while time.time() < deadline:
        _, job = http_json("GET", f"/api/jobs/{job_id}")
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert job and job["status"] == "completed", f"Render failed: {job}"

    with urllib.request.urlopen(f"{BASE_URL}{job['video_url']}", timeout=20) as vr:
        mp4 = vr.read()
        assert vr.status == 200 and len(mp4) > 20_000

    with urllib.request.urlopen(f"{BASE_URL}{job['download_url']}", timeout=20) as dr:
        assert dr.status == 200 and len(dr.read()) == len(mp4)

    # Clean up temporary test MP4
    st_dv, _ = http_json("DELETE", f"/api/videos/{job['filename']}")
    assert st_dv == 200
    print(f"[PASS] 7. Storyboard, scene regeneration & persistent MP4 render ({len(mp4)} bytes)")


def test_zero_emojis_in_studio_ui() -> None:
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u20E3]|&#(?:12\d{3}|10024|11015|9654|65039);")
    for rel in ("web/index.html", "web/styles.css", "web/app.js", "server.py"):
        hits = emoji_re.findall((BASE_DIR / rel).read_text(encoding="utf-8"))
        assert not hits, f"Found emojis in {rel}: {hits}"
    print("[PASS] 8. Zero emojis across Enterprise SaaS UI & backend")


def test_photorealistic_presenters_and_no_cartoon() -> None:
    for fname in ("presenter_female.png", "presenter_male.png"):
        with urllib.request.urlopen(f"{BASE_URL}/static/assets/{fname}", timeout=15) as r:
            data = r.read()
            assert r.status == 200 and len(data) > 100_000, f"Invalid asset {fname}"
    for rel, forbidden in (
        ("web/index.html", "mini-avatar-head"),
        ("web/styles.css", "mini-avatar-head"),
        ("src/video_generator.py", "_draw_viseme_mouth"),
    ):
        assert forbidden not in (BASE_DIR / rel).read_text(encoding="utf-8"), f"Found {forbidden} in {rel}"
    print("[PASS] 9. Photorealistic Male & Female presenter assets verified (zero cartoon avatar)")


def test_custom_product_and_direct_text_kb() -> None:
    st_c, created = http_json(
        "POST",
        "/api/products",
        {
            "name": "UrbanWear Test Apparel",
            "industry": "Clothing & Apparel",
            "tagline": "Organic cotton wholesale clothing for boutiques",
            "initial_text": "# UrbanWear Apparel\nOrganic cotton T-shirts start at $9.50 per unit with MOQ 50 pieces.",
        },
    )
    assert st_c == 200 and created["product"]["name"] == "UrbanWear Test Apparel", created
    pkey = created["product"]["product_key"]

    st_cfg, cfg = http_json("GET", "/api/config")
    assert st_cfg == 200 and any(p["key"] == pkey for p in cfg["products"])

    st_tx, tx = http_json(
        "POST",
        "/api/kb/upload-text",
        {
            "product_key": pkey,
            "title": "delivery_faq",
            "content": "# Delivery & Exchanges\nExpress bulk apparel shipping takes 10 business days worldwide.",
        },
    )
    assert st_tx == 200 and tx["filename"] == "delivery_faq.md", tx

    st_s1, s1 = http_json("POST", "/api/kb/search", {"product_key": pkey, "query": "bulk apparel shipping", "top_k": 2})
    assert st_s1 == 200 and any("10 business days" in r["text"] for r in s1["results"])

    st_s2, s2 = http_json("POST", "/api/kb/search", {"product_key": "pulsecrm_ai", "query": "Organic cotton T-shirts MOQ", "top_k": 2})
    assert st_s2 == 200 and not any("UrbanWear Apparel" in r["text"] for r in s2["results"])

    # Cannot delete built-in product
    st_bi, _ = http_json("DELETE", "/api/products/pulsecrm_ai")
    assert st_bi == 400

    # Clean up custom product
    st_del, del_res = http_json("DELETE", f"/api/products/{pkey}")
    assert st_del == 200 and del_res["deleted"] is True
    print("[PASS] 10. Custom product creation, direct text KB input & isolation verified")


if __name__ == "__main__":
    test_core_routes_and_security()
    test_product_isolation_and_hybrid_rag()
    test_upload_dedup_versioning_and_delete()
    test_grounded_qa_and_strict_abstention()
    test_persona_differentiation()
    test_leads_crm_overview_and_analytics()
    test_storyboard_and_persistent_video_render()
    test_zero_emojis_in_studio_ui()
    test_photorealistic_presenters_and_no_cartoon()
    test_custom_product_and_direct_text_kb()
    print("\nALL PLATFORM VERIFICATION TESTS PASSED!")
