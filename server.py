"""FastAPI Backend & REST API for SalesAgent AI (AI Sales Enablement Platform).

Provides:
- Interactive Swagger / OpenAPI docs at /docs
- Enterprise 7-page SaaS Studio served at /
- Product-isolated SQLite + Hybrid RAG Knowledge Base (CRUD, dedup, versioning, reranking)
- Persona-aware Gemini LLM Storyboard, Scene Regeneration, Live Q&A & Abstention Guardrails
- Persistent Background MP4 Video Render Jobs (queued -> processing -> completed/failed + retry)
- Leads & Prospects CRM, Real Overview KPIs, Analytics, and Workspace Settings
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import database as db
from src.config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    AVAILABLE_VOICES,
    BASE_DIR,
    BUYER_PERSONAS,
    DB_PATH,
    DEFAULT_PRODUCT_KEY,
    DEFAULT_TTS_VOICE,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_MODEL,
    INDUSTRIES,
    KNOWLEDGE_BASE_DIR,
    MAX_UPLOAD_SIZE_MB,
    OUTPUTS_DIR,
    PRESENTATION_STYLES,
    PRESENTERS,
    PRODUCT_PROFILES,
    ProductProfile,
    get_logger,
    has_valid_gemini_key,
)
from src.llm_agent import DemoScene, DemoScript, SalesDemoAgent, estimate_lead_insight
from src.rag_engine import KnowledgeBaseRAG
from src.video_generator import generate_sales_demo_video, generate_single_qa_video

logger = get_logger("salesagent.api")

WEB_DIR = BASE_DIR / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)

_RAG_CACHE: dict[tuple[str, str], KnowledgeBaseRAG] = {}
_VIDEO_RENDER_LOCK = asyncio.Lock()


def _list_all_profiles() -> dict[str, ProductProfile]:
    merged: dict[str, ProductProfile] = dict(PRODUCT_PROFILES)
    for row in db.list_products():
        pkey = row["product_key"]
        if pkey in merged:
            continue
        merged[pkey] = ProductProfile(
            key=pkey,
            name=row["name"],
            industry=row["industry"],
            tagline=row.get("tagline") or f"Custom {row['industry']} knowledge workspace",
            kb_dir=KNOWLEDGE_BASE_DIR / pkey,
            personas=row.get("personas") or BUYER_PERSONAS[:4],
            default_topic=row.get("default_topic") or f"{row['name']} Product Overview, Key Benefits & Pricing",
            sample_questions=row.get("sample_questions")
            or [
                "What are your pricing plans?",
                "What are the main features or offerings?",
                "What business problems does this solve?",
                "How does ordering or onboarding work?",
                "What guarantees or support are included?",
            ],
        )
    return merged


def _resolve_profile(product_key: str) -> ProductProfile:
    all_profiles = _list_all_profiles()
    profile = all_profiles.get(product_key)
    if profile is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown product '{product_key}'. Available: {', '.join(all_profiles.keys())}",
        )
    return profile


def _resolve_api_key(api_key_override: str | None) -> str:
    candidate = (api_key_override or "").strip()
    return candidate if candidate else GEMINI_API_KEY


def _key_fingerprint(api_key: str) -> str:
    if not has_valid_gemini_key(api_key):
        return "offline"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _get_rag(product_key: str, api_key_override: str | None = None) -> tuple[ProductProfile, KnowledgeBaseRAG, str]:
    profile = _resolve_profile(product_key)
    effective_key = _resolve_api_key(api_key_override)
    cache_key = (profile.key, _key_fingerprint(effective_key))
    rag = _RAG_CACHE.get(cache_key)
    if rag is None:
        rag = KnowledgeBaseRAG(
            kb_dir=profile.kb_dir,
            api_key=effective_key,
            product_id=profile.key,
        )
        _RAG_CACHE[cache_key] = rag
    return profile, rag, effective_key


def _invalidate_rag_cache(product_key: str) -> None:
    for k in [key for key in _RAG_CACHE if key[0] == product_key]:
        _RAG_CACHE.pop(k, None)


def _startup_sync() -> None:
    db.init_db()
    for p_key in _list_all_profiles():
        try:
            _get_rag(p_key, None)
        except Exception as exc:
            logger.warning("Startup KB sync warning for %s: %s", p_key, exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(_startup_sync)
    logger.info("SalesAgent AI platform initialized.")
    yield


app = FastAPI(
    title="SalesAgent AI — Enterprise Sales Enablement API",
    description="Product-Isolated Hybrid RAG + Google Gemini LLM + Audio-Reactive Video Studio + Lead Intelligence",
    version="3.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    elapsed_ms = int(round((time.time() - t0) * 1000))
    if request.url.path.startswith("/api/"):
        logger.info("%s %s -> %s (%d ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class StoryboardRequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    persona: str = Field(..., min_length=1)
    industry: str = Field(default="B2B SaaS")
    company_name: str = Field(default="")
    challenges: str = Field(default="")
    topic: str = Field(..., min_length=1)
    num_scenes: int = Field(default=3, ge=2, le=5)
    presentation_style: str = Field(default="ai_presenter")
    api_key: str | None = Field(default=None)


class RegenerateSceneRequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    scene_number: int = Field(..., ge=1, le=10)
    persona: str = Field(default="VP of Sales")
    industry: str = Field(default="B2B SaaS")
    company_name: str = Field(default="")
    topic: str = Field(..., min_length=1)
    instruction: str = Field(default="")
    api_key: str | None = Field(default=None)


class ScenePayload(BaseModel):
    scene_number: int = Field(default=1, ge=1)
    visual_badge: str = Field(default="SCENE")
    slide_title: str = Field(..., min_length=1)
    subtitle: str = Field(default="")
    bullet_points: list[str] = Field(default_factory=list)
    highlight_metric: str = Field(default="KB Verified")
    narration_script: str = Field(..., min_length=1)
    sources: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)


class RenderVideoRequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    title: str = Field(default="SalesAgent AI Product Demo")
    target_persona: str = Field(default="Enterprise Buyer")
    industry: str = Field(default="B2B SaaS")
    company_name: str = Field(default="")
    presentation_style: str = Field(default="ai_presenter")
    voice: str = Field(default=DEFAULT_TTS_VOICE)
    presenter_gender: str = Field(default="auto")
    include_intro_outro: bool = Field(default=True)
    include_captions: bool = Field(default=True)
    scenes: list[ScenePayload] = Field(..., min_length=1)


class QARequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    question: str = Field(..., min_length=1)
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    voice: str = Field(default=DEFAULT_TTS_VOICE)
    presenter_gender: str = Field(default="auto")
    render_video: bool = Field(default=True)
    include_captions: bool = Field(default=True)
    lead_id: int | None = Field(default=None)
    api_key: str | None = Field(default=None)


class KBSearchRequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=12)
    api_key: str | None = Field(default=None)


class KBTextUploadRequest(BaseModel):
    product_key: str = Field(default=DEFAULT_PRODUCT_KEY)
    title: str = Field(default="product_overview")
    content: str = Field(..., min_length=10)
    api_key: str | None = Field(default=None)


class ProductCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    industry: str = Field(default="B2B SaaS")
    tagline: str = Field(default="")
    default_topic: str = Field(default="")
    doc_title: str = Field(default="01_product_overview")
    initial_text: str = Field(default="")
    api_key: str | None = Field(default=None)


class LeadCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    company: str = Field(..., min_length=1)
    email: str = Field(default="")
    designation: str = Field(default="")
    product_id: str = Field(default=DEFAULT_PRODUCT_KEY)
    interest_level: str = Field(default="Medium")
    follow_up_status: str = Field(default="New Lead")
    notes: str = Field(default="")


class LeadUpdateRequest(BaseModel):
    interest_level: str | None = None
    follow_up_status: str | None = None
    notes: str | None = None
    designation: str | None = None
    email: str | None = None


class SettingsUpdateRequest(BaseModel):
    workspace_name: str | None = None
    company_brand: str | None = None
    default_voice: str | None = None
    default_presentation_style: str | None = None
    default_num_scenes: str | None = None
    include_intro_outro: str | None = None
    include_captions: str | None = None


# ---------------------------------------------------------------------------
# Studio Frontend Route
# ---------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_studio() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Studio UI web/index.html not found.")
    return FileResponse(str(index_file))


# ---------------------------------------------------------------------------
# Configuration, Overview & Analytics Endpoints
# ---------------------------------------------------------------------------
@app.api_route("/api/config", methods=["GET", "HEAD"])
async def get_config() -> dict[str, Any]:
    """Return safe frontend configuration (never exposes API keys or secrets)."""
    all_profiles = _list_all_profiles()
    products = [
        {
            "key": p.key,
            "name": p.name,
            "industry": p.industry,
            "tagline": p.tagline,
            "personas": p.personas,
            "default_topic": p.default_topic,
            "sample_questions": p.sample_questions,
            "is_builtin": p.key in PRODUCT_PROFILES,
        }
        for p in all_profiles.values()
    ]
    return {
        "products": products,
        "voices": AVAILABLE_VOICES,
        "default_voice": DEFAULT_TTS_VOICE,
        "default_product": DEFAULT_PRODUCT_KEY,
        "presentation_styles": PRESENTATION_STYLES,
        "presenters": PRESENTERS,
        "industries": INDUSTRIES,
        "buyer_personas": BUYER_PERSONAS,
        "has_server_api_key": has_valid_gemini_key(),
        "llm_model": GEMINI_MODEL,
        "embedding_model": GEMINI_EMBEDDING_MODEL,
        "max_upload_mb": MAX_UPLOAD_SIZE_MB,
        "allowed_extensions": sorted(ALLOWED_UPLOAD_EXTENSIONS),
        "settings": db.get_settings(),
    }


@app.get("/api/overview")
async def get_overview(product_key: str = "all") -> dict[str, Any]:
    """Return real DB-computed KPIs, trends, recent videos, activity, and follow-ups."""
    if product_key != "all":
        _resolve_profile(product_key)
    return await asyncio.to_thread(db.get_overview_metrics, product_key)


@app.get("/api/analytics")
async def get_analytics() -> dict[str, Any]:
    """Return real DB-computed analytics across videos, Q&A, Knowledge Base, and leads."""
    return await asyncio.to_thread(db.get_analytics_metrics)


# ---------------------------------------------------------------------------
# Knowledge Base & Hybrid RAG Explorer Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/kb/stats")
async def get_kb_stats(
    product_key: str = DEFAULT_PRODUCT_KEY,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
) -> dict[str, Any]:
    profile, rag, _ = await asyncio.to_thread(_get_rag, product_key, x_gemini_api_key)
    stats = rag.get_stats()
    docs = db.list_documents(profile.key)
    return {
        **stats,
        "product_key": profile.key,
        "product_name": profile.name,
        "documents_list": docs,
    }


@app.get("/api/kb/documents")
async def list_kb_documents(product_key: str = "all") -> dict[str, Any]:
    if product_key != "all":
        _resolve_profile(product_key)
    docs = await asyncio.to_thread(db.list_documents, product_key)
    return {"documents": docs}


@app.get("/api/kb/documents/{doc_id}/preview")
async def preview_kb_document(doc_id: int) -> dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = db.get_document_chunks(doc_id)
    return {"document": doc, "chunks": chunks}


@app.post("/api/kb/upload")
async def upload_kb_document(
    product_key: str = Form(DEFAULT_PRODUCT_KEY),
    file: UploadFile = File(...),
    api_key: str = Form(""),
) -> dict[str, Any]:
    profile = _resolve_profile(product_key)
    raw_name = Path(file.filename or "").name
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing filename.")

    payload = await file.read()
    _, rag, _ = await asyncio.to_thread(_get_rag, profile.key, api_key)
    try:
        result = await asyncio.to_thread(rag.ingest_file, raw_name, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _invalidate_rag_cache(profile.key)
    if result.get("duplicate"):
        db.log_activity("kb_duplicate", f"Duplicate upload skipped: {result['filename']}", profile.key)
    else:
        db.log_activity(
            "kb_upload",
            f"Indexed {result['filename']} (v{result['version']}) for {profile.name}",
            profile.key,
        )
    return {
        **result,
        "documents": db.list_documents(profile.key),
    }


@app.post("/api/products")
async def create_product_workspace(req: ProductCreateRequest) -> dict[str, Any]:
    """Create a new isolated product/category workspace with optional initial KB text."""
    clean_name = req.name.strip()
    slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or f"product_{uuid.uuid4().hex[:6]}"
    all_profiles = _list_all_profiles()
    if slug in all_profiles:
        slug = f"{slug}_{uuid.uuid4().hex[:4]}"

    industry = req.industry.strip() or "Other"
    tagline = req.tagline.strip() or f"{clean_name} — {industry} sales demo & knowledge workspace."
    default_topic = req.default_topic.strip() or f"{clean_name}: Key Offerings, Value & Pricing"
    sample_questions = [
        "What are your pricing plans?",
        "What are the main features or offerings?",
        "What business problems does this solve?",
        "How does ordering or onboarding work?",
        "What guarantees or support are included?",
    ]

    kb_dir = KNOWLEDGE_BASE_DIR / slug
    kb_dir.mkdir(parents=True, exist_ok=True)
    record = db.create_custom_product(
        product_key=slug,
        name=clean_name,
        industry=industry,
        tagline=tagline,
        default_topic=default_topic,
        personas=list(BUYER_PERSONAS),
        sample_questions=sample_questions,
    )

    indexed_doc = None
    if req.initial_text.strip():
        raw_title = Path(req.doc_title.strip() or "01_product_overview").name
        safe_base = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_title).strip("._") or "01_product_overview"
        if not safe_base.lower().endswith((".md", ".txt")):
            safe_base += ".md"
        _, rag, _ = await asyncio.to_thread(_get_rag, slug, req.api_key)
        res = await asyncio.to_thread(rag.ingest_file, safe_base, req.initial_text.strip().encode("utf-8"))
        indexed_doc = res.get("document")
        _invalidate_rag_cache(slug)

    db.log_activity("product_created", f"Created product workspace: {clean_name} ({industry})", slug)
    return {"product": record, "indexed_document": indexed_doc}


@app.delete("/api/products/{product_key}")
async def remove_product_workspace(product_key: str) -> dict[str, Any]:
    if product_key in PRODUCT_PROFILES:
        raise HTTPException(status_code=400, detail="Built-in starter products cannot be deleted.")
    deleted = db.delete_custom_product(product_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Product workspace not found.")
    _invalidate_rag_cache(product_key)
    kb_dir = KNOWLEDGE_BASE_DIR / product_key
    if kb_dir.exists() and kb_dir.is_dir():
        shutil.rmtree(kb_dir, ignore_errors=True)
    db.log_activity("product_deleted", f"Deleted custom product workspace: {deleted['name']}", None)
    return {"deleted": True, "product_key": product_key}


@app.post("/api/kb/upload-text")
async def upload_kb_text(req: KBTextUploadRequest) -> dict[str, Any]:
    """Allow typing or pasting product details directly into an isolated Knowledge Base without creating a file first."""
    profile = _resolve_profile(req.product_key)
    raw_title = Path(req.title.strip() or "product_overview").name
    safe_base = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_title).strip("._") or "product_overview"
    if not safe_base.lower().endswith((".md", ".txt")):
        safe_base += ".md"

    _, rag, _ = await asyncio.to_thread(_get_rag, profile.key, req.api_key)
    try:
        result = await asyncio.to_thread(rag.ingest_file, safe_base, req.content.strip().encode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _invalidate_rag_cache(profile.key)
    if result.get("duplicate"):
        db.log_activity("kb_duplicate", f"Duplicate text content skipped: {result['filename']}", profile.key)
    else:
        db.log_activity(
            "kb_upload_text",
            f"Saved & indexed text '{result['filename']}' (v{result['version']}) for {profile.name}",
            profile.key,
        )
    return {
        **result,
        "documents": db.list_documents(profile.key),
    }


@app.post("/api/kb/documents/{doc_id}/reindex")
async def reindex_kb_document(
    doc_id: int,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
) -> dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    profile, rag, _ = await asyncio.to_thread(_get_rag, doc["product_id"], x_gemini_api_key)
    try:
        updated = await asyncio.to_thread(rag.reindex_document, doc_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _invalidate_rag_cache(profile.key)
    db.log_activity("kb_reindex", f"Re-indexed {updated['filename']} ({profile.name})", profile.key)
    return {"document": updated, "stats": rag.get_stats()}


@app.delete("/api/kb/documents/{doc_id}")
async def delete_kb_document(doc_id: int) -> dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    profile, rag, _ = await asyncio.to_thread(_get_rag, doc["product_id"], None)
    deleted = await asyncio.to_thread(rag.delete_document_by_id, doc_id)
    _invalidate_rag_cache(profile.key)
    db.log_activity("kb_delete", f"Deleted {deleted['filename']} from {profile.name}", profile.key)
    return {"deleted": deleted, "stats": rag.get_stats()}


@app.post("/api/kb/search")
async def search_kb(req: KBSearchRequest) -> dict[str, Any]:
    """Run Hybrid (Dense + BM25) search + reranking against the isolated product KB."""
    _, rag, _ = await asyncio.to_thread(_get_rag, req.product_key, req.api_key)
    res = await asyncio.to_thread(rag.retrieve_detailed, req.query, req.top_k)
    return {
        "product_id": res.product_id,
        "embedding_mode": res.embedding_mode,
        "has_relevant_evidence": res.has_relevant_evidence,
        "best_score": round(res.best_score, 4),
        "results": [
            {
                "source": r.chunk.source,
                "section": r.chunk.section,
                "page_number": r.chunk.page_number,
                "version": r.chunk.version,
                "score": round(r.rerank_score, 4),
                "dense_score": round(r.dense_score, 4),
                "bm25_score": round(r.bm25_score, 4),
                "rerank_score": round(r.rerank_score, 4),
                "relevance_label": r.relevance_label,
                "text": r.chunk.text,
            }
            for r in res.chunks
        ],
    }


@app.post("/api/kb/rag-test")
async def rag_explorer_test(req: KBSearchRequest) -> dict[str, Any]:
    """Full RAG Explorer endpoint: Hybrid Retrieval + Reranking + Grounded Gemini Answer."""
    profile, rag, effective_key = await asyncio.to_thread(_get_rag, req.product_key, req.api_key)
    res = await asyncio.to_thread(rag.retrieve_detailed, req.query, req.top_k)
    agent = SalesDemoAgent(rag=rag, product_name=profile.name, api_key=effective_key)
    qa = await asyncio.to_thread(agent.answer_question, req.query, [])
    return {
        "product_id": profile.key,
        "product_name": profile.name,
        "embedding_mode": res.embedding_mode,
        "has_relevant_evidence": res.has_relevant_evidence,
        "best_score": round(res.best_score, 4),
        "answer": qa.spoken_answer,
        "mode": qa.mode,
        "grounded": qa.grounded,
        "unverified_claims": qa.unverified_claims,
        "detected_intent": qa.detected_intent,
        "results": [
            {
                "source": r.chunk.source,
                "section": r.chunk.section,
                "page_number": r.chunk.page_number,
                "version": r.chunk.version,
                "dense_score": round(r.dense_score, 4),
                "bm25_score": round(r.bm25_score, 4),
                "rerank_score": round(r.rerank_score, 4),
                "relevance_label": r.relevance_label,
                "text": r.chunk.text,
            }
            for r in res.chunks
        ],
    }


# ---------------------------------------------------------------------------
# Video Studio: Storyboard, Scene Regeneration & Persistent Render Jobs
# ---------------------------------------------------------------------------
@app.post("/api/storyboard")
async def create_storyboard(req: StoryboardRequest) -> dict[str, Any]:
    profile, rag, effective_key = await asyncio.to_thread(_get_rag, req.product_key, req.api_key)
    agent = SalesDemoAgent(rag=rag, product_name=profile.name, api_key=effective_key)
    script = await asyncio.to_thread(
        agent.generate_demo_script,
        req.topic,
        req.persona,
        req.num_scenes,
        req.industry,
        req.company_name,
        req.challenges,
        req.presentation_style,
    )
    db.log_activity(
        "storyboard_created",
        f"Planned {len(script.scenes)}-scene {profile.name} storyboard for {req.persona}",
        profile.key,
    )
    return {
        "title": script.title,
        "target_persona": script.target_persona,
        "industry": script.industry,
        "company_name": script.company_name,
        "presentation_style": script.presentation_style,
        "persona_strategy": script.persona_strategy,
        "mode": script.mode,
        "embedding_mode": rag.embedding_mode,
        "scenes": [asdict(s) for s in script.scenes],
    }


@app.post("/api/storyboard/regenerate-scene")
async def regenerate_single_scene(req: RegenerateSceneRequest) -> dict[str, Any]:
    profile, rag, effective_key = await asyncio.to_thread(_get_rag, req.product_key, req.api_key)
    agent = SalesDemoAgent(rag=rag, product_name=profile.name, api_key=effective_key)
    scene = await asyncio.to_thread(
        agent.regenerate_scene,
        req.scene_number,
        req.topic,
        req.persona,
        req.industry,
        req.company_name,
        req.instruction,
    )
    return {"scene": asdict(scene)}


async def _execute_render_job(
    job_id: str,
    script: DemoScript,
    output_filename: str,
    voice: str,
    brand_header: str,
    product_id: str,
    presentation_style: str,
    include_intro_outro: bool,
    include_captions: bool,
    presenter_gender: str = "auto",
) -> None:
    current_stage = "tts_and_render"

    def _on_progress(pct: float, msg: str) -> None:
        nonlocal current_stage
        if "TTS" in msg:
            current_stage = "tts_synthesis"
        elif "Rendering" in msg:
            current_stage = "frame_rendering"
        elif "Compiling" in msg or "validating" in msg:
            current_stage = "mp4_encoding"
        db.update_render_job(
            job_id,
            status="processing",
            progress=round(float(pct), 3),
            stage_message=msg,
        )

    try:
        db.update_render_job(job_id, status="processing", progress=0.02, stage_message="Starting video render pipeline...")
        async with _VIDEO_RENDER_LOCK:
            out_path = await asyncio.to_thread(
                generate_sales_demo_video,
                script,
                output_filename,
                voice,
                brand_header,
                _on_progress,
                presentation_style,
                include_intro_outro,
                include_captions,
                presenter_gender,
            )
        size_kb = round(out_path.stat().st_size / 1024.0, 1)
        db.update_render_job(
            job_id,
            status="completed",
            progress=1.0,
            stage_message="HD Sales Demo MP4 completed",
            filename=out_path.name,
            size_kb=size_kb,
            completed_at=time.time(),
            error_stage=None,
            error_message=None,
        )
        db.log_activity("video_rendered", f"Rendered {out_path.name} ({size_kb} KB)", product_id)
    except Exception as exc:
        logger.exception("Render job %s failed at %s", job_id, current_stage)
        db.update_render_job(
            job_id,
            status="failed",
            stage_message=f"Failed during {current_stage}",
            error_stage=current_stage,
            error_message=str(exc)[:400],
        )
        db.log_activity("video_failed", f"Render failed ({current_stage}): {str(exc)[:120]}", product_id)


@app.post("/api/render-video")
async def start_render_video(req: RenderVideoRequest) -> dict[str, Any]:
    profile = _resolve_profile(req.product_key)
    if not req.scenes:
        raise HTTPException(status_code=400, detail="At least one scene is required.")

    style = req.presentation_style if req.presentation_style in PRESENTATION_STYLES else "ai_presenter"
    scenes = [
        DemoScene(
            scene_number=idx,
            visual_badge=s.visual_badge,
            slide_title=s.slide_title,
            subtitle=s.subtitle,
            bullet_points=s.bullet_points,
            highlight_metric=s.highlight_metric,
            narration_script=s.narration_script,
            sources=s.sources,
            citations=s.citations,
        )
        for idx, s in enumerate(req.scenes, start=1)
    ]
    script = DemoScript(
        title=req.title,
        target_persona=req.target_persona,
        scenes=scenes,
        industry=req.industry,
        company_name=req.company_name,
        presentation_style=style,
    )

    job_id = uuid.uuid4().hex[:10]
    output_filename = f"{profile.key}_demo_{int(time.time())}_{job_id[:4]}.mp4"
    script_payload = {
        "title": req.title,
        "target_persona": req.target_persona,
        "industry": req.industry,
        "company_name": req.company_name,
        "presentation_style": style,
        "presenter_gender": req.presenter_gender,
        "include_intro_outro": req.include_intro_outro,
        "include_captions": req.include_captions,
        "scenes": [asdict(s) for s in scenes],
    }

    db.create_render_job(
        job_id=job_id,
        product_id=profile.key,
        title=req.title,
        persona=req.target_persona,
        industry=req.industry,
        company_name=req.company_name,
        presentation_style=style,
        voice=req.voice,
        filename=output_filename,
        script_payload=script_payload,
    )

    asyncio.create_task(
        _execute_render_job(
            job_id=job_id,
            script=script,
            output_filename=output_filename,
            voice=req.voice,
            brand_header=profile.name,
            product_id=profile.key,
            presentation_style=style,
            include_intro_outro=req.include_intro_outro,
            include_captions=req.include_captions,
            presenter_gender=req.presenter_gender,
        )
    )
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/jobs/{job_id}/retry")
async def retry_render_job(job_id: str) -> dict[str, Any]:
    job = db.get_render_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found.")
    if not job.get("script_json"):
        raise HTTPException(status_code=400, detail="Job does not contain stored storyboard payload to retry.")

    payload = json.loads(job["script_json"])
    profile = _resolve_profile(job["product_id"])
    scenes = [DemoScene(**s) for s in payload["scenes"]]
    script = DemoScript(
        title=payload["title"],
        target_persona=payload["target_persona"],
        scenes=scenes,
        industry=payload.get("industry", "B2B SaaS"),
        company_name=payload.get("company_name", ""),
        presentation_style=payload.get("presentation_style", "ai_presenter"),
    )
    new_filename = f"{profile.key}_demo_{int(time.time())}_{job_id[:4]}.mp4"
    db.update_render_job(
        job_id,
        status="queued",
        progress=0.0,
        stage_message="Retrying render job...",
        filename=new_filename,
        error_stage=None,
        error_message=None,
    )
    asyncio.create_task(
        _execute_render_job(
            job_id=job_id,
            script=script,
            output_filename=new_filename,
            voice=job["voice"],
            brand_header=profile.name,
            product_id=profile.key,
            presentation_style=script.presentation_style,
            include_intro_outro=bool(payload.get("include_intro_outro", True)),
            include_captions=bool(payload.get("include_captions", True)),
            presenter_gender=str(payload.get("presenter_gender", "auto")),
        )
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
async def get_render_job(job_id: str) -> dict[str, Any]:
    job = db.get_render_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Unknown render job '{job_id}'.")
    return job


@app.get("/api/jobs")
async def list_jobs(product_key: str = "all", limit: int = 25) -> dict[str, Any]:
    if product_key != "all":
        _resolve_profile(product_key)
    return {"jobs": db.list_render_jobs(limit=limit, product_id=product_key)}


# ---------------------------------------------------------------------------
# Live AI Sales Q&A Endpoint
# ---------------------------------------------------------------------------
@app.post("/api/qa")
async def answer_live_qa(req: QARequest) -> dict[str, Any]:
    t0 = time.time()
    profile, rag, effective_key = await asyncio.to_thread(_get_rag, req.product_key, req.api_key)
    agent = SalesDemoAgent(rag=rag, product_name=profile.name, api_key=effective_key)
    qa = await asyncio.to_thread(agent.answer_question, req.question, req.chat_history)

    sources_list = sorted({r.chunk.source for r in qa.retrieved_chunks})
    video_url: str | None = None
    download_url: str | None = None
    qa_filename: str | None = None

    if req.render_video:
        qa_filename = f"{profile.key}_qa_{int(time.time())}_{uuid.uuid4().hex[:4]}.mp4"
        async with _VIDEO_RENDER_LOCK:
            out_path = await asyncio.to_thread(
                generate_single_qa_video,
                qa.slide_title,
                qa.visual_badge,
                qa.bullet_points,
                qa.highlight_metric,
                qa.spoken_answer,
                sources_list,
                qa_filename,
                req.voice,
                profile.name,
                req.include_captions,
                req.presenter_gender,
            )
        video_url = f"/outputs/{out_path.name}"
        download_url = f"/api/videos/{out_path.name}/download"

    elapsed_ms = int(round((time.time() - t0) * 1000))
    serialized_sources = [
        {
            "source": r.chunk.source,
            "section": r.chunk.section,
            "page_number": r.chunk.page_number,
            "version": r.chunk.version,
            "score": round(float(r.rerank_score), 4),
            "dense_score": round(float(r.dense_score), 4),
            "bm25_score": round(float(r.bm25_score), 4),
            "rerank_score": round(float(r.rerank_score), 4),
            "relevance_label": r.relevance_label,
            "excerpt": r.chunk.text[:260],
        }
        for r in qa.retrieved_chunks
    ]

    db.log_qa(
        product_id=profile.key,
        lead_id=req.lead_id,
        question=req.question,
        answer=qa.spoken_answer,
        detected_intent=qa.detected_intent,
        grounded=qa.grounded,
        sources=serialized_sources,
        response_time_ms=elapsed_ms,
        video_filename=qa_filename,
    )
    db.log_activity("qa_answered", f"[{qa.detected_intent}] {req.question[:80]}", profile.key)

    if req.lead_id is not None:
        lead = db.get_lead_detail(req.lead_id)
        if lead:
            qs = db.get_lead_questions(req.lead_id)
            est = estimate_lead_insight(profile.name, lead.get("designation", ""), qs)
            update_fields: dict[str, Any] = {"ai_insight": est["insight"]}
            if lead.get("interest_is_ai_estimated", 1) == 1:
                update_fields["interest_level"] = est["interest_level"]
            db.update_lead(req.lead_id, **update_fields)

    return {
        "spoken_answer": qa.spoken_answer,
        "slide_title": qa.slide_title,
        "visual_badge": qa.visual_badge,
        "bullet_points": qa.bullet_points,
        "highlight_metric": qa.highlight_metric,
        "mode": qa.mode,
        "detected_intent": qa.detected_intent,
        "is_objection": qa.is_objection,
        "follow_up_recommendation": qa.follow_up_recommendation,
        "grounded": qa.grounded,
        "unverified_claims": qa.unverified_claims,
        "response_time_ms": elapsed_ms,
        "video_url": video_url,
        "download_url": download_url,
        "sources": serialized_sources,
    }


# ---------------------------------------------------------------------------
# Leads & Prospects CRM Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/leads")
async def get_leads(search: str = "", product_id: str = "all", status: str = "all") -> dict[str, Any]:
    leads = db.list_leads(search=search, product_id=product_id, status=status)
    all_leads = db.list_leads()
    return {
        "leads": leads,
        "summary": {
            "total": len(all_leads),
            "new_leads": sum(1 for l in all_leads if l["follow_up_status"] == "New Lead"),
            "high_interest": sum(1 for l in all_leads if l["interest_level"] == "High"),
            "follow_ups_pending": sum(1 for l in all_leads if l["follow_up_status"] in ("New Lead", "Pending")),
        },
    }


@app.post("/api/leads")
async def create_lead_endpoint(req: LeadCreateRequest) -> dict[str, Any]:
    profile = _resolve_profile(req.product_id)
    est = estimate_lead_insight(profile.name, req.designation, [])
    lead = db.create_lead(
        name=req.name.strip(),
        company=req.company.strip(),
        email=req.email.strip(),
        designation=req.designation.strip(),
        product_id=profile.key,
        interest_level=req.interest_level or est["interest_level"],
        interest_is_ai_estimated=1,
        follow_up_status=req.follow_up_status,
        ai_insight=est["insight"],
        notes=req.notes.strip(),
    )
    db.log_activity("lead_created", f"Captured lead: {lead['name']} ({lead['company']})", profile.key)
    return {"lead": lead}


@app.get("/api/leads/{lead_id}")
async def get_lead_detail_endpoint(lead_id: int) -> dict[str, Any]:
    lead = db.get_lead_detail(lead_id)
    if not lead:
        raise HTTPException(status_code=404, detail="Lead not found.")
    return {"lead": lead}


@app.patch("/api/leads/{lead_id}")
async def update_lead_endpoint(lead_id: int, req: LeadUpdateRequest) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if req.interest_level is not None:
        updates["interest_level"] = req.interest_level
        updates["interest_is_ai_estimated"] = 0  # manually reviewed by salesperson
    if req.follow_up_status is not None:
        updates["follow_up_status"] = req.follow_up_status
    if req.notes is not None:
        updates["notes"] = req.notes
    if req.designation is not None:
        updates["designation"] = req.designation
    if req.email is not None:
        updates["email"] = req.email

    updated = db.update_lead(lead_id, **updates)
    if not updated:
        raise HTTPException(status_code=404, detail="Lead not found.")
    db.log_activity("lead_updated", f"Updated lead {updated['name']} -> {updated['follow_up_status']}", updated["product_id"])
    return {"lead": updated}


@app.delete("/api/leads/{lead_id}")
async def delete_lead_endpoint(lead_id: int) -> dict[str, Any]:
    deleted = db.delete_lead(lead_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Lead not found.")
    return {"deleted": True, "lead_id": lead_id}


# ---------------------------------------------------------------------------
# Generated Video Library & Settings Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/videos")
async def list_videos() -> dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mp4s = [p for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
    mp4s.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    jobs_by_file = {j["filename"]: j for j in db.list_render_jobs(limit=100) if j.get("filename")}

    videos = []
    for p in mp4s:
        j = jobs_by_file.get(p.name, {})
        videos.append(
            {
                "filename": p.name,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "video_url": f"/outputs/{p.name}",
                "download_url": f"/api/videos/{p.name}/download",
                "modified_ts": p.stat().st_mtime,
                "product_id": j.get("product_id", p.name.split("_demo_")[0] if "_demo_" in p.name else "custom"),
                "title": j.get("title", p.name),
                "presentation_style": j.get("presentation_style", "ai_presenter"),
            }
        )
    return {"videos": videos}


@app.get("/api/videos/{filename}/download")
async def download_video(filename: str) -> FileResponse:
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    file_path = OUTPUTS_DIR / filename
    if not file_path.is_file() or file_path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Video file not found.")
    return FileResponse(path=str(file_path), filename=filename, media_type="video/mp4")


@app.delete("/api/videos/{filename}")
async def delete_video(filename: str) -> dict[str, Any]:
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    file_path = OUTPUTS_DIR / filename
    if not file_path.is_file() or file_path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Video file not found.")
    file_path.unlink()
    db.delete_render_job_by_filename(filename)
    db.log_activity("video_deleted", f"Deleted generated video {filename}", None)
    return {"deleted": True, "filename": filename}


@app.get("/api/settings")
async def get_workspace_settings() -> dict[str, Any]:
    video_bytes = sum(p.stat().st_size for p in OUTPUTS_DIR.glob("*.mp4") if p.is_file())
    doc_bytes = sum(
        p.stat().st_size
        for prof in _list_all_profiles().values()
        for p in prof.kb_dir.glob("*")
        if p.is_file()
    )
    db_bytes = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    return {
        "settings": db.get_settings(),
        "storage": {
            "videos_mb": round(video_bytes / (1024 * 1024), 2),
            "documents_kb": round(doc_bytes / 1024, 1),
            "database_kb": round(db_bytes / 1024, 1),
        },
        "security": {
            "gemini_key_configured": has_valid_gemini_key(),
            "keys_exposed_to_frontend": False,
            "product_isolation": True,
            "prompt_injection_delimiters": True,
            "upload_size_limit_mb": MAX_UPLOAD_SIZE_MB,
            "allowed_upload_types": sorted(ALLOWED_UPLOAD_EXTENSIONS),
        },
    }


@app.patch("/api/settings")
async def update_workspace_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    saved = db.update_settings(updates)
    db.log_activity("settings_updated", "Updated workspace configuration", None)
    return {"settings": saved}


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("server:app", host=host, port=port, reload=False)
