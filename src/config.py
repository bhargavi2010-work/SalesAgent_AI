"""Central configuration & Multi-Product Knowledge Base profiles."""

from __future__ import annotations

import logging
import os
import socket
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
OUTPUTS_DIR = BASE_DIR / "outputs"
STORAGE_DIR = BASE_DIR / "storage"
ASSETS_DIR = BASE_DIR / "web" / "assets"
DB_PATH = STORAGE_DIR / "salesagent.db"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Structured Logger (never logs secrets or API keys)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# LLM & Embedding configuration
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# RAG & Upload configuration
CHUNK_SIZE: int = 650
CHUNK_OVERLAP: int = 100
DEFAULT_TOP_K: int = 4
RAG_RELEVANCE_THRESHOLD: float = 0.24
MAX_UPLOAD_SIZE_MB: int = 10
ALLOWED_UPLOAD_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}

# Neural TTS Voices (edge-tts)
AVAILABLE_VOICES: dict[str, str] = {
    "Aria (US Female - Sales Presenter)": "en-US-AriaNeural",
    "Guy (US Male - Solutions Architect)": "en-US-GuyNeural",
    "Sonia (UK Female - Enterprise Advisor)": "en-GB-SoniaNeural",
    "Ryan (UK Male - Enterprise Advisor)": "en-GB-RyanNeural",
    "Neerja (IN Female - Product Specialist)": "en-IN-NeerjaNeural",
    "Prabhat (IN Male - Technical Architect)": "en-IN-PrabhatNeural",
}
DEFAULT_TTS_VOICE: str = os.getenv("DEFAULT_TTS_VOICE", "en-US-AriaNeural")

PRESENTERS: dict[str, dict[str, str]] = {
    "auto": {"label": "Auto (Match Selected Voice)", "gender": "auto"},
    "female": {
        "label": "Female Executive Presenter",
        "gender": "female",
        "image": "/static/assets/presenter_female.png",
    },
    "male": {
        "label": "Male Solutions Architect",
        "gender": "male",
        "image": "/static/assets/presenter_male.png",
    },
}

# Video Rendering configuration
VIDEO_WIDTH: int = 1280
VIDEO_HEIGHT: int = 720
VIDEO_FPS: int = 24

PRESENTATION_STYLES: dict[str, str] = {
    "ai_presenter": "Audio-Reactive AI Presenter",
    "voiceover_showcase": "Voiceover + Product Showcase",
    "slide_deck": "Executive Slide Presentation",
}

INDUSTRIES: list[str] = [
    "B2B SaaS",
    "FinTech",
    "Healthcare",
    "Retail & E-Commerce",
    "Clothing & Apparel",
    "Education & EdTech",
    "Hospitality & Travel",
    "Real Estate",
    "Enterprise IT",
]

BUYER_PERSONAS: list[str] = [
    "CFO",
    "VP of Sales",
    "CTO",
    "HR Manager",
    "CEO / Founder",
    "Operations Director",
]


@dataclass(frozen=True)
class ProductProfile:
    """Metadata and Knowledge Base path for each switchable demo product."""

    key: str
    name: str
    industry: str
    tagline: str
    kb_dir: Path
    personas: list[str]
    default_topic: str
    sample_questions: list[str]
    accent_rgb: tuple[int, int, int] = (37, 99, 235)


PRODUCT_PROFILES: dict[str, ProductProfile] = {
    "pulsecrm_ai": ProductProfile(
        key="pulsecrm_ai",
        name="PulseCRM AI",
        industry="B2B AI CRM & Sales Automation",
        tagline="AI-powered lead scoring, autonomous follow-ups, and predictive revenue intelligence.",
        kb_dir=KNOWLEDGE_BASE_DIR / "pulsecrm_ai",
        personas=[
            "VP of Sales",
            "CFO",
            "CTO",
            "CEO / Founder",
        ],
        default_topic="AI Lead Scoring, Call Intelligence & 32x ROI",
        sample_questions=[
            "What are your pricing plans?",
            "How does integration work?",
            "What security features are available?",
            "How long does onboarding take?",
            "What business problems does this solve?",
        ],
        accent_rgb=(37, 99, 235),
    ),
    "finflow_ai": ProductProfile(
        key="finflow_ai",
        name="FinFlow AI",
        industry="FinTech Autonomous Finance & AP Automation",
        tagline="Zero-touch invoice OCR, 3-way PO matching, fraud detection, and live cash forecasting.",
        kb_dir=KNOWLEDGE_BASE_DIR / "finflow_ai",
        personas=[
            "CFO",
            "CTO",
            "Operations Director",
            "CEO / Founder",
        ],
        default_topic="Zero-Touch Invoice OCR, 3-Way PO Matching & 5x Faster Close",
        sample_questions=[
            "What are your pricing plans?",
            "How does integration work?",
            "What security features are available?",
            "How long does onboarding take?",
            "What business problems does this solve?",
        ],
        accent_rgb=(14, 165, 233),
    ),
    "skillforge_ai": ProductProfile(
        key="skillforge_ai",
        name="SkillForge AI",
        industry="EdTech Enterprise Learning & AI Upskilling",
        tagline="Adaptive skill diagnostics, 24/7 RAG AI Tutor, and instant auto-course generation.",
        kb_dir=KNOWLEDGE_BASE_DIR / "skillforge_ai",
        personas=[
            "HR Manager",
            "CTO",
            "CFO",
            "Operations Director",
        ],
        default_topic="24/7 AI Tutor, Auto-Course Generator & 3.1x Completion",
        sample_questions=[
            "What are your pricing plans?",
            "How does integration work?",
            "What security features are available?",
            "How long does onboarding take?",
            "What business problems does this solve?",
        ],
        accent_rgb=(79, 70, 229),
    ),
}

DEFAULT_PRODUCT_KEY: str = "pulsecrm_ai"


def has_valid_gemini_key(api_key: str | None = None) -> bool:
    """Return True if a non-placeholder Gemini API key is available."""
    key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    return bool(key) and key != "your_gemini_api_key_here"


def can_reach_gemini(timeout: float = 1.5) -> bool:
    """Fast socket reachability check so offline environments fail over immediately."""
    try:
        with socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_presenter_gender(voice: str, presenter_gender: str = "auto") -> str:
    """Resolve concrete 'male' or 'female' presenter based on explicit selection or TTS voice."""
    if presenter_gender in {"male", "female"}:
        return presenter_gender
    low = (voice or "").lower()
    if any(token in low for token in ("guy", "ryan", "prabhat")):
        return "male"
    return "female"
