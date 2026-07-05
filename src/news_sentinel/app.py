import asyncio

import streamlit as st
from pydantic_ai.usage import UsageLimits

from news_sentinel.agent import (
    SentinelDeps,
    _build_model,
    research_agent,
    run_sentinel,
)
from news_sentinel.apex_context import load_apex_context
from news_sentinel.config import Settings
from news_sentinel.models import PaperContent, WeeklyDigest
from news_sentinel.renderer import render_digest

# ── Page config ───────────────────────────────────────────────────

st.set_page_config(
    page_title="News Sentinel",
    page_icon="🔬",
    layout="wide",
)

# ── Session state init ────────────────────────────────────────────

if "settings" not in st.session_state:
    st.session_state.settings = Settings()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": str, "content": str}
if "message_history" not in st.session_state:
    st.session_state.message_history = None  # PydanticAI message history
if "loaded_papers" not in st.session_state:
    st.session_state.loaded_papers = {}  # dict[str, PaperContent]
if "digest_result" not in st.session_state:
    st.session_state.digest_result = None

settings: Settings = st.session_state.settings

# ── Sidebar ───────────────────────────────────────────────────────

with st.sidebar:
    st.title("News Sentinel")
    st.caption("High-signal ArXiv paper discovery")

    mode = st.radio(
        "Mode",
        ["Digest", "Research"],
        help="Digest: weekly top papers. Research: find papers, go deep, compare.",
    )

    st.divider()

    paper_count = st.slider("Papers to select", 1, 10, settings.final_paper_count)
    settings.final_paper_count = paper_count

    st.divider()
    st.caption(f"Model: {settings.model_name}")
    st.caption(f"Topics: {', '.join(settings.topic_list)}")


# ── Helper: render a digest as markdown ───────────────────────────


def render_digest_markdown(digest: WeeklyDigest) -> str:
    lines = []
    lines.append(f"## Weekly Digest — {digest.week_of}")
    lines.append(f"> {digest.executive_summary}")
    lines.append("---")

    for paper in digest.papers:
        lines.append(f"### [{paper.title}]({paper.pdf_url})")
        lines.append("")
        lines.append("**What's the problem?**")
        lines.append(paper.problem)
        lines.append("")
        lines.append("**What's the result?**")
        lines.append(paper.result)
        lines.append("")
        lines.append("**Why does this work? (math)**")
        lines.append(paper.why_it_works)
        lines.append("")
        lines.append("**How do I apply it?**")
        lines.append(paper.general_application)
        lines.append("")
        lines.append("**How do I apply it to Apex?**")
        lines.append(paper.apex_application)
        lines.append("")
        lines.append("---")

    return "\n\n".join(lines)


# ── Digest Mode ───────────────────────────────────────────────────

if mode == "Digest":
    st.header("Weekly Digest")
    st.write(
        f"Searches {len(settings.topic_list)} topics, picks the top "
        f"{settings.final_paper_count} papers, and synthesizes them."
    )

    if st.button("Generate Digest", type="primary"):
        with st.spinner("Fetching papers and running synthesis..."):
            digest = asyncio.run(run_sentinel(settings))
            st.session_state.digest_result = digest

            # Also save to file
            filepath = render_digest(digest, settings.output_dir)
            st.success(f"Saved to {filepath}")

    if st.session_state.digest_result:
        digest = st.session_state.digest_result
        md = render_digest_markdown(digest)
        st.markdown(md)

        st.download_button(
            "Download Markdown",
            data=md,
            file_name=f"digest-{digest.week_of}.md",
            mime="text/markdown",
        )

# ── Research Mode (unified ask + chat) ───────────────────────────

elif mode == "Research":
    st.header("Research")
    st.write(
        "Find papers, get structured synthesis, then go deep — "
        "ask follow-ups, read full PDFs, compare papers."
    )

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask about research papers..."):
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Run agent
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                apex_context = load_apex_context()
                deps = SentinelDeps(
                    settings=settings,
                    candidates=[],
                    apex_context=apex_context,
                    loaded_papers=st.session_state.loaded_papers,
                )
                model = _build_model(settings)

                result = asyncio.run(
                    research_agent.run(
                        prompt,
                        deps=deps,
                        model=model,
                        message_history=st.session_state.message_history,
                        usage_limits=UsageLimits(request_limit=15),
                    )
                )

                response = result.output
                st.markdown(response)

                # Update state
                st.session_state.message_history = result.all_messages()
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": response}
                )

    # Sidebar info for research
    with st.sidebar:
        st.divider()
        loaded = st.session_state.loaded_papers
        if loaded:
            st.subheader("Loaded Papers")
            for pid, paper in loaded.items():
                st.caption(f"- {paper.title}")
        if st.button("Clear Session"):
            st.session_state.chat_history = []
            st.session_state.message_history = None
            st.session_state.loaded_papers = {}
            st.rerun()
