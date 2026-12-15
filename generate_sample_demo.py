"""CLI script to test the Multi-Product AI Sales Demo Video pipeline end-to-end.

Usage:
    python generate_sample_demo.py                 # defaults to pulsecrm_ai
    python generate_sample_demo.py finflow_ai      # FinTech AI demo
    python generate_sample_demo.py skillforge_ai   # EdTech AI demo
"""

from __future__ import annotations

import sys

from src.config import DEFAULT_PRODUCT_KEY, OUTPUTS_DIR, PRODUCT_PROFILES
from src.llm_agent import SalesDemoAgent
from src.rag_engine import KnowledgeBaseRAG
from src.video_generator import generate_sales_demo_video


def main() -> None:
    product_key = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PRODUCT_KEY
    if product_key not in PRODUCT_PROFILES:
        print(f"Unknown product '{product_key}'. Choose from: {', '.join(PRODUCT_PROFILES.keys())}")
        sys.exit(1)

    profile = PRODUCT_PROFILES[product_key]
    print(f"1. Initializing Knowledge Base & RAG Vector Store for {profile.name}...")
    rag = KnowledgeBaseRAG(
        kb_dir=profile.kb_dir,
        index_path=OUTPUTS_DIR / f"vector_index_{profile.key}.json",
    )
    print("   KB Stats:", rag.get_stats())

    print("2. Planning Sales Demo Script with LLM Agent...")
    agent = SalesDemoAgent(rag=rag, product_name=profile.name)
    script = agent.generate_demo_script(
        topic=profile.default_topic,
        target_persona=profile.personas[0],
        num_scenes=3,
    )
    print(f"   Generated '{script.title}' ({len(script.scenes)} scenes, mode={script.mode})")

    print("3. Synthesizing Speech & Rendering Lip-Synced HD MP4 Video...")
    output = generate_sales_demo_video(
        script=script,
        output_filename=f"sample_{profile.key}_demo.mp4",
        brand_header=profile.name,
        progress_callback=lambda pct, msg: print(f"   [{int(pct * 100):3d}%] {msg}"),
    )
    print(f"\nDone! Video saved to: {output} ({output.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
