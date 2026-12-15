"""Streamlit Web Application — Multi-Product AI Sales Demo Video Agent.

Features:
1. Multi-Product Knowledge Base Switcher (PulseCRM AI, FinFlow AI, SkillForge AI + Custom Upload)
2. Automated Multi-Scene AI Sales Demo MP4 Video Generator (RAG + Gemini LLM + Neural TTS + Lip-Synced Avatar)
3. Live Interactive AI Sales Demo Q&A (Conversational Memory + Grounded Video Replies + Source Citations)
4. Knowledge Base Manager & Semantic Vector Search Explorer
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from src.config import (
    AVAILABLE_VOICES,
    GEMINI_API_KEY,
    OUTPUTS_DIR,
    PRODUCT_PROFILES,
    ProductProfile,
    has_valid_gemini_key,
)
from src.llm_agent import DemoScript, SalesDemoAgent
from src.rag_engine import KnowledgeBaseRAG
from src.video_generator import generate_sales_demo_video, generate_single_qa_video

st.set_page_config(
    page_title="AI Sales Demo Video Agent | Multi-Product RAG + LLM",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #3b1230 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 {
        color: #f8fafc;
        margin: 0 0 0.3rem 0;
        font-size: 1.8rem;
    }
    .hero-banner p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.98rem;
    }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        background: rgba(56, 189, 248, 0.14);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_rag_and_agent(profile: ProductProfile, api_key: str) -> tuple[KnowledgeBaseRAG, SalesDemoAgent]:
    cache_key = f"rag::{profile.key}::{api_key[:8] if api_key else 'offline'}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = KnowledgeBaseRAG(
            kb_dir=profile.kb_dir,
            api_key=api_key,
            index_path=OUTPUTS_DIR / f"vector_index_{profile.key}.json",
        )
    rag: KnowledgeBaseRAG = st.session_state[cache_key]
    agent = SalesDemoAgent(rag=rag, product_name=profile.name, api_key=api_key)
    return rag, agent


# ------------------------------------------------------------------
# Sidebar Configuration & Multi-Product Switcher
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Select Demo Product (KB)")
    product_options = {f"{p.name} — {p.industry}": k for k, p in PRODUCT_PROFILES.items()}
    selected_product_label = st.selectbox(
        "Active Product Knowledge Base",
        list(product_options.keys()),
        help="Switch between built-in product Knowledge Bases or upload your own docs in Tab 3.",
    )
    selected_product_key = product_options[selected_product_label]
    profile = PRODUCT_PROFILES[selected_product_key]

    # Reset product-specific state when user switches product
    if st.session_state.get("active_product_key") != selected_product_key:
        st.session_state["active_product_key"] = selected_product_key
        st.session_state.pop("demo_script", None)
        st.session_state.pop("demo_video_path", None)
        st.session_state["qa_history"] = []

    st.caption(profile.tagline)
    st.divider()

    st.markdown("### AI Pipeline Settings")
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=GEMINI_API_KEY,
        type="password",
        help="Get a free key at aistudio.google.com/apikey. Works in Offline RAG Fallback mode even without a key.",
    )

    if has_valid_gemini_key(api_key_input):
        st.success("LLM & Embeddings: Gemini Active")
    else:
        st.info("Offline RAG Fallback Mode (add Gemini key for live LLM)")

    voice_label = st.selectbox("Neural TTS Presenter Voice", list(AVAILABLE_VOICES.keys()))
    selected_voice = AVAILABLE_VOICES[voice_label]

    rag, agent = get_rag_and_agent(profile, api_key_input)
    stats = rag.get_stats()

    st.divider()
    st.markdown("### Knowledge Base Status")
    col_a, col_b = st.columns(2)
    col_a.metric("Documents", stats["documents"])
    col_b.metric("Indexed Chunks", stats["chunks"])
    st.caption(f"**Vector Index:** `{stats['embedding_mode']}`")
    st.caption(f"**Sources:** {stats['sources'] or 'None'}")

    st.divider()
    st.markdown(
        """
        **AI Stack Used**
        - **RAG:** Section Chunker + Cosine Vector Store
        - **LLM:** Google Gemini (`gemini-3.5-flash-lite`)
        - **Embeddings:** `gemini-embedding-001` / TF-IDF
        - **Speech:** Neural TTS (`edge-tts`)
        - **Video:** Audio-Synced Lip-Sync Avatar + HD Slides
        """
    )


# ------------------------------------------------------------------
# Header Banner
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>AI Sales Demo Video Agent — {profile.name}</h1>
        <p>Domain-agnostic Python AI Agent combining <b>Knowledge Base RAG</b>, <b>Gemini LLM Orchestration</b>, <b>Neural TTS</b>, and an <b>Audio-Synced Video Presenter</b>.</p>
        <div style="margin-top:0.7rem;">
            <span class="pill">{profile.industry}</span>
            <span class="pill">RAG + Vector Store</span>
            <span class="pill">Google Gemini LLM</span>
            <span class="pill">Neural TTS</span>
            <span class="pill">Lip-Synced MP4 Avatar</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


tab_generator, tab_live_qa, tab_kb = st.tabs(
    [
        "MP4 Sales Demo Generator",
        "Live Interactive Video Q&A",
        "Knowledge Base & RAG Explorer",
    ]
)


# ------------------------------------------------------------------
# TAB 1: Multi-Scene MP4 Sales Demo Video Generator
# ------------------------------------------------------------------
with tab_generator:
    st.subheader(f"Generate a Personalized {profile.name} Sales Demo Video (.mp4)")
    st.caption(
        "The agent retrieves grounded facts from the active Knowledge Base, plans a multi-scene storyboard with the LLM, "
        "synthesizes neural voiceover, and renders an HD lip-synced presenter video."
    )

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        persona = st.selectbox(
            "Target Prospect Persona",
            profile.personas,
            key=f"persona_{profile.key}",
        )
    with c2:
        topic = st.text_input(
            "Sales Demo Focus / Topic",
            value=profile.default_topic,
            key=f"topic_{profile.key}",
        )
    with c3:
        num_scenes = st.slider("Scenes", min_value=2, max_value=4, value=3)

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        if st.button("1. Generate RAG + LLM Storyboard", type="primary", use_container_width=True):
            with st.spinner(f"Retrieving {profile.name} Knowledge Base chunks and planning scenes..."):
                script = agent.generate_demo_script(
                    topic=topic,
                    target_persona=persona,
                    num_scenes=num_scenes,
                )
                st.session_state["demo_script"] = script
                st.session_state.pop("demo_video_path", None)

    script: DemoScript | None = st.session_state.get("demo_script")
    if script:
        st.success(f"Storyboard ready: **{script.title}** (Mode: `{script.mode}`)")

        for scene in script.scenes:
            with st.expander(
                f"Scene {scene.scene_number}: [{scene.visual_badge}] {scene.slide_title} — {scene.highlight_metric}",
                expanded=(scene.scene_number == 1),
            ):
                sc_left, sc_right = st.columns([1, 1])
                with sc_left:
                    st.markdown(f"**Subtitle:** {scene.subtitle}")
                    st.markdown("**Slide Bullets:**")
                    for b in scene.bullet_points:
                        st.markdown(f"- {b}")
                    st.markdown(f"**Highlight Metric:** `{scene.highlight_metric}`")
                with sc_right:
                    scene.narration_script = st.text_area(
                        "Spoken Narration Script (editable)",
                        value=scene.narration_script,
                        height=120,
                        key=f"narr_{profile.key}_{scene.scene_number}",
                    )
                    st.caption(f"KB Sources: {', '.join(scene.sources)}")

        with col_btn2:
            if st.button("2. Render Lip-Synced HD MP4 Video", use_container_width=True):
                progress_bar = st.progress(0.0, text="Starting AI Video Pipeline...")

                def _on_progress(pct: float, msg: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, pct)), text=msg)

                ts = int(time.time())
                video_path = generate_sales_demo_video(
                    script=script,
                    output_filename=f"{profile.key}_demo_{ts}.mp4",
                    voice=selected_voice,
                    brand_header=profile.name,
                    progress_callback=_on_progress,
                )
                st.session_state["demo_video_path"] = str(video_path)

    video_path_str = st.session_state.get("demo_video_path")
    if video_path_str and Path(video_path_str).exists():
        st.divider()
        st.markdown(f"### Generated {profile.name} AI Sales Demo Video")
        video_bytes = Path(video_path_str).read_bytes()
        st.video(video_bytes)
        st.download_button(
            label="Download HD Sales Demo (.mp4)",
            data=video_bytes,
            file_name=Path(video_path_str).name,
            mime="video/mp4",
            type="primary",
        )


# ------------------------------------------------------------------
# TAB 2: Live Interactive AI Video Q&A
# ------------------------------------------------------------------
with tab_live_qa:
    st.subheader(f"Ask the {profile.name} AI Sales Agent Live")
    st.caption(
        "Ask any prospect question (pricing, ROI, integrations, security, onboarding). "
        "The agent runs RAG retrieval, maintains conversation memory, and responds as a talking AI Video Presenter."
    )

    render_video_reply = st.toggle("Render Talking AI Avatar Video for Each Reply", value=True)

    st.markdown("**Quick Prospect Questions:**")
    q_cols = st.columns(max(1, len(profile.sample_questions)))
    triggered_q = None
    for idx, sq in enumerate(profile.sample_questions):
        if q_cols[idx].button(sq, use_container_width=True, key=f"sq_{profile.key}_{idx}"):
            triggered_q = sq

    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    user_q = st.chat_input(f"Ask a prospect question about {profile.name}...")
    active_question = triggered_q or user_q

    if active_question:
        st.session_state["qa_history"].append({"role": "user", "content": active_question})
        with st.spinner("Searching Knowledge Base & generating grounded AI video response..."):
            qa = agent.answer_question(active_question, chat_history=st.session_state["qa_history"])
            video_file = None
            if render_video_reply:
                ts = int(time.time())
                sources = sorted({r.chunk.source for r in qa.retrieved_chunks})
                video_file = str(
                    generate_single_qa_video(
                        slide_title=qa.slide_title,
                        visual_badge=qa.visual_badge,
                        bullet_points=qa.bullet_points,
                        highlight_metric=qa.highlight_metric,
                        spoken_answer=qa.spoken_answer,
                        sources=sources,
                        output_filename=f"{profile.key}_qa_{ts}.mp4",
                        voice=selected_voice,
                        brand_header=profile.name,
                    )
                )

            st.session_state["qa_history"].append(
                {
                    "role": "assistant",
                    "content": qa.spoken_answer,
                    "slide_title": qa.slide_title,
                    "highlight_metric": qa.highlight_metric,
                    "bullets": qa.bullet_points,
                    "video_path": video_file,
                    "mode": qa.mode,
                    "sources": [
                        {
                            "source": r.chunk.source,
                            "section": r.chunk.section,
                            "score": round(r.score, 3),
                            "excerpt": r.chunk.text[:220],
                        }
                        for r in qa.retrieved_chunks
                    ],
                }
            )

    for turn in st.session_state["qa_history"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant":
                if turn.get("video_path") and Path(turn["video_path"]).exists():
                    st.video(Path(turn["video_path"]).read_bytes())
                with st.expander("RAG Retrieval & Grounding Sources"):
                    st.caption(f"LLM Mode: `{turn.get('mode', 'rag')}` | Metric: `{turn.get('highlight_metric', '')}`")
                    for s in turn.get("sources", []):
                        st.markdown(
                            f"- **{s['source']}** → *{s['section']}* (Cosine Score: `{s['score']}`)\n"
                            f"  > {s['excerpt']}..."
                        )


# ------------------------------------------------------------------
# TAB 3: Knowledge Base & Semantic Vector Search Explorer
# ------------------------------------------------------------------
with tab_kb:
    st.subheader(f"{profile.name} Knowledge Base & Vector Search Inspector")
    left_kb, right_kb = st.columns([1, 1])

    with left_kb:
        st.markdown("#### Add Custom Product Document")
        st.caption(
            f"Upload any `.md` or `.txt` document into `{profile.name}` to immediately re-index the RAG Vector Store."
        )
        uploaded = st.file_uploader("Upload Knowledge Base File", type=["md", "txt"])
        if uploaded is not None:
            content = uploaded.read().decode("utf-8", errors="ignore")
            if st.button("Index Document into Vector Store", type="primary"):
                total_chunks = rag.add_document(uploaded.name, content)
                st.success(f"Indexed `{uploaded.name}`! Vector Store now has {total_chunks} chunks.")
                st.rerun()

    with right_kb:
        st.markdown("#### Test Semantic Vector Retrieval")
        search_q = st.text_input(
            "Enter a query to inspect top-k retrieved chunks",
            value="pricing ROI integrations",
            key=f"search_{profile.key}",
        )
        if search_q:
            hits = rag.retrieve(search_q, top_k=4)
            for idx, h in enumerate(hits, start=1):
                st.markdown(
                    f"**#{idx} — `{h.chunk.source}` | {h.chunk.section}** "
                    f"(Similarity: `{h.score:.3f}`)"
                )
                st.code(h.chunk.text[:350], language="markdown")
