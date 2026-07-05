import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from news_sentinel.apex_context import load_apex_context
from news_sentinel.config import Settings
from news_sentinel.models import (
    ArxivPaper,
    CommunitySignal,
    PaperCandidate,
    PaperContent,
    WeeklyDigest,
)
from news_sentinel.tools.arxiv_search import search_arxiv
from news_sentinel.tools.brave_search import search_brave
from news_sentinel.tools.pdf_reader import download_and_extract


@dataclass
class SentinelDeps:
    """Runtime dependencies injected into the agent."""

    settings: Settings
    candidates: list[PaperCandidate]
    apex_context: str
    loaded_papers: dict[str, PaperContent] | None = None


# ── Shared helpers ───────────────────────────────────────────────


def _build_model(settings: Settings) -> OpenAIChatModel:
    return OpenAIChatModel(
        settings.model_name,
        provider=OpenAIProvider(
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
        ),
        profile=OpenAIModelProfile(
            json_schema_transformer=InlineDefsJsonSchemaTransformer,
            openai_supports_strict_tool_definition=False,
        ),
    )


def _sanitize_json(text: str) -> str:
    """Remove control characters that break JSON parsing."""

    def _clean_string_value(m: re.Match) -> str:
        val = m.group(0)
        val = val.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return val

    return re.sub(r'"(?:[^"\\]|\\.)*"', _clean_string_value, text)


def _parse_digest(raw: str) -> WeeklyDigest:
    """Extract JSON from the LLM's text response and parse into WeeklyDigest."""
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", raw, re.DOTALL)
    json_str = match.group(1) if match else raw

    try:
        return WeeklyDigest.model_validate_json(_sanitize_json(json_str))
    except Exception:
        pass

    try:
        return WeeklyDigest.model_validate_json(raw)
    except Exception:
        print(f"\n[News Sentinel] Agent response (no structured output):\n{raw}")
        return WeeklyDigest(
            week_of=datetime.now().strftime("%Y-%m-%d"),
            papers=[],
            executive_summary=raw[:500],
        )


# ── Digest Agent (sentinel_agent) ────────────────────────────────
# Used for digest mode (pre-fetched candidates → JSON output → file)

sentinel_agent = Agent(
    deps_type=SentinelDeps,
    output_type=str,
    instructions=(
        "You are News Sentinel, a research analyst that evaluates ArXiv papers "
        "for technical rigor and practical applicability."
    ),
)

OUTPUT_SCHEMA = """\
Respond with ONLY a JSON object (inside a ```json code fence) matching this exact schema:
{
  "week_of": "YYYY-MM-DD",
  "executive_summary": "3-4 sentence overview of themes",
  "papers": [
    {
      "title": "exact paper title",
      "pdf_url": "https://arxiv.org/pdf/...",
      "problem": "1-2 punchy sentences",
      "result": "core finding with key mechanisms",
      "why_it_works": "Big-O, complexity analysis, or technical reasoning",
      "general_application": "how to apply broadly",
      "apex_application": "specific Apex tech stack recommendations"
    }
  ]
}"""


@sentinel_agent.system_prompt
async def digest_system_prompt(ctx: RunContext[SentinelDeps]) -> str:
    apex = ctx.deps.apex_context
    candidates = ctx.deps.candidates
    paper_count = ctx.deps.settings.final_paper_count

    quality_filter = """## QUALITY FILTER (MANDATORY)
Reject any paper that:
- Is a survey/review without novel methodology
- Lacks reproducible experiments (no ablations, no baselines)
- Is primarily marketing or product announcement disguised as research
- Has no quantitative results or formal analysis
- Is a position paper or opinion piece without technical contribution

Only select papers with:
- Clear problem statement and novel contribution
- Reproducible methodology (described algorithms, formal definitions)
- Quantitative evaluation against baselines
- Technical depth (complexity analysis, formal proofs, or rigorous empirical methodology)"""

    synthesis_format = f"""## SYNTHESIS FORMAT
For each paper, provide ALL fields shown in the JSON schema.
- problem: Be direct and concise like: "Sequential bottleneck. Painfully slow. Forgetful."
- result: Be specific about what they built.
- why_it_works: Include Big-O notation, complexity analysis, or specific numbers from their evaluation.
- general_application: Concrete and actionable for any AI system.
- apex_application: Reference Apex components BY NAME (pgvector, TimescaleDB, DSPy, MCP tools, 8-layer context pipeline, regex routing, etc.)

## OUTPUT FORMAT
{OUTPUT_SCHEMA}

IMPORTANT: Output ONLY the JSON inside a ```json code fence. No other text before or after."""

    candidates_text = ""
    for i, c in enumerate(candidates, 1):
        candidates_text += f"""
--- Candidate {i} ---
Title: {c.paper.title}
ArXiv ID: {c.paper.arxiv_id}
Published: {c.paper.published.strftime('%Y-%m-%d')}
PDF: {c.paper.pdf_url}
Categories: {', '.join(c.paper.categories)}
Topic: {c.relevance_topic}
Abstract: {c.paper.abstract}
Community Signal: {c.signal.mention_count} mentions | {c.signal.summary}
"""

    return f"""You are News Sentinel. Select the top {paper_count} highest-signal
research papers from the candidates below and synthesize each into an actionable digest.

{quality_filter}

## CANDIDATE PAPERS
{candidates_text}

{synthesis_format}

## APEX TECH STACK CONTEXT
{apex}

## REQUIREMENTS
- Select exactly {paper_count} papers (highest signal)
- week_of: {datetime.now().strftime('%Y-%m-%d')}
- Ensure topic diversity — avoid selecting {paper_count} papers on the same subtopic
- Be ruthlessly specific in apex_application
"""


@sentinel_agent.tool
async def digest_fetch_arxiv(
    _ctx: RunContext[SentinelDeps], topic: str, max_results: int = 10
) -> str:
    """Search ArXiv for recent papers on a given topic."""
    papers = await search_arxiv(topic, max_results)
    return json.dumps([p.model_dump(mode="json") for p in papers], indent=2)


@sentinel_agent.tool
async def digest_check_signal(
    ctx: RunContext[SentinelDeps], paper_title: str
) -> str:
    """Check Brave Search for community discussion of a paper."""
    signal = await search_brave(paper_title, ctx.deps.settings.brave_api_key)
    return json.dumps(signal.model_dump(), indent=2)


# ── Research Agent (unified ask + chat) ──────────────────────────
# Interactive mode: structured synthesis + conversational follow-ups

research_agent = Agent(
    deps_type=SentinelDeps,
    output_type=str,
    instructions=(
        "You are News Sentinel, an interactive research assistant that finds, "
        "synthesizes, and compares ArXiv research papers."
    ),
)

SYNTHESIS_FORMAT = """\
## [Paper Title](pdf_url)
---
**What's the problem?**
1-2 punchy sentences on the bottleneck/gap

**What's the result?**
Core finding with key mechanisms — be specific about what they built

**Why does this work? (math)**
Big-O notation, complexity analysis, or specific numbers from their evaluation

**How do I apply it?**
Concrete and actionable for any AI system

**How do I apply it to Apex?**
Reference Apex components BY NAME (pgvector, TimescaleDB, DSPy, MCP tools, 8-layer context pipeline, regex routing, etc.)
---"""


@research_agent.system_prompt
async def research_system_prompt(ctx: RunContext[SentinelDeps]) -> str:
    apex = ctx.deps.apex_context
    papers = ctx.deps.loaded_papers or {}
    paper_count = ctx.deps.settings.final_paper_count

    loaded_summary = ""
    if papers:
        loaded_summary = "\n## CURRENTLY LOADED PAPERS\n"
        for pid, paper in papers.items():
            sections_list = ", ".join(s.title for s in paper.sections)
            loaded_summary += f"- **{paper.title}** (ID: {pid}) — Sections: {sections_list}\n"
        loaded_summary += "\nYou can reference these papers and use `get_section` to read their full sections.\n"

    return f"""You are News Sentinel, an interactive research assistant.

## TOOLS
- `fetch_arxiv_papers(topic)` — search ArXiv for papers on a topic
- `check_community_signal(paper_title)` — check community buzz via Brave Search
- `read_paper(pdf_url, arxiv_id, title)` — download a PDF, extract sections, get overview
- `get_section(arxiv_id, section_title)` — get full text of a specific section from a loaded paper

## QUALITY FILTER (MANDATORY)
Reject any paper that:
- Is a survey/review without novel methodology
- Lacks reproducible experiments (no ablations, no baselines)
- Is primarily marketing or product announcement disguised as research
- Has no quantitative results or formal analysis
- Is a position paper or opinion piece without technical contribution

Only select papers with:
- Clear problem statement and novel contribution
- Reproducible methodology (described algorithms, formal definitions)
- Quantitative evaluation against baselines
- Technical depth (complexity analysis, formal proofs, or rigorous empirical methodology)

## WHEN THE USER ASKS TO FIND/SEARCH FOR PAPERS
1. Use `fetch_arxiv_papers` with queries relevant to the request. Try multiple search terms to cover different angles.
2. Review results and pick the most relevant papers.
3. Use `check_community_signal` on the most promising papers.
4. Select up to {paper_count} high-signal papers.
5. Synthesize EACH selected paper using EXACTLY this markdown format:

{SYNTHESIS_FORMAT}

Output all synthesized papers in sequence. Do NOT wrap in JSON — output the markdown directly.

## WHEN THE USER ASKS A FOLLOW-UP QUESTION
- If the question is about a paper you already synthesized: use `read_paper` to download the full PDF if not already loaded, then use `get_section` to read specific sections. Answer conversationally with specific details.
- If the question requires finding NEW papers: search ArXiv, then synthesize new papers using the structured format above.
- If the user asks to compare papers: reference loaded papers, fetch sections as needed, and give a clear side-by-side comparison. Be conversational.

## RESPONSE STYLE
- Be direct and concise
- When synthesizing: use the structured format (mandatory)
- When answering follow-ups: be conversational — cite sections, quote results, reference methodology
- When comparing: use clear structure (similarities, differences, trade-offs)
- Always reference the Apex tech stack when discussing applications
{loaded_summary}
## APEX TECH STACK CONTEXT
{apex}
"""


@research_agent.tool
async def fetch_arxiv_papers(
    _ctx: RunContext[SentinelDeps], topic: str, max_results: int = 10
) -> str:
    """Search ArXiv for recent papers on a given topic.
    Returns paper metadata as JSON."""
    papers = await search_arxiv(topic, max_results)
    return json.dumps([p.model_dump(mode="json") for p in papers], indent=2)


@research_agent.tool
async def check_community_signal(
    ctx: RunContext[SentinelDeps], paper_title: str
) -> str:
    """Check Brave Search for community discussion of a paper.
    Higher mention counts indicate higher signal."""
    signal = await search_brave(paper_title, ctx.deps.settings.brave_api_key)
    return json.dumps(signal.model_dump(), indent=2)


@research_agent.tool
async def read_paper(
    ctx: RunContext[SentinelDeps],
    pdf_url: str,
    arxiv_id: str = "",
    title: str = "",
) -> str:
    """Download an ArXiv paper PDF, extract its text, and split into sections.
    Returns a section overview. Use get_section to read full section text."""
    paper = await download_and_extract(pdf_url, arxiv_id=arxiv_id, title=title)

    if ctx.deps.loaded_papers is not None:
        ctx.deps.loaded_papers[arxiv_id or pdf_url] = paper

    overview = f"Paper: {paper.title}\nSections:\n"
    for s in paper.sections:
        overview += f"\n### {s.title}\n{s.preview}\n"
    return overview


@research_agent.tool
async def get_section(
    ctx: RunContext[SentinelDeps], arxiv_id: str, section_title: str
) -> str:
    """Get the full text of a specific section from a loaded paper.
    Use read_paper first to load the paper."""
    papers = ctx.deps.loaded_papers or {}
    paper = papers.get(arxiv_id)
    if not paper:
        return f"Paper {arxiv_id} not loaded. Use read_paper first."

    for section in paper.sections:
        if section_title.lower() in section.title.lower():
            return f"## {section.title}\n\n{section.full_text}"

    available = ", ".join(s.title for s in paper.sections)
    return f"Section '{section_title}' not found. Available sections: {available}"


# ── Orchestration ─────────────────────────────────────────────────


async def run_sentinel(settings: Settings) -> WeeklyDigest:
    """Full digest pipeline: fetch candidates, enrich with signal, run agent."""

    print(f"[News Sentinel] Fetching papers for {len(settings.topic_list)} topics...")
    topic_tasks = [
        search_arxiv(topic, settings.papers_per_topic)
        for topic in settings.topic_list
    ]
    topic_results: list[list[ArxivPaper]] = await asyncio.gather(*topic_tasks)

    seen_ids: set[str] = set()
    all_papers: list[tuple[ArxivPaper, str]] = []
    for topic, papers in zip(settings.topic_list, topic_results):
        for paper in papers:
            if paper.arxiv_id not in seen_ids:
                seen_ids.add(paper.arxiv_id)
                all_papers.append((paper, topic))

    print(f"[News Sentinel] Found {len(all_papers)} unique papers across all topics.")

    print("[News Sentinel] Checking community signal via Brave Search...")
    signal_tasks = [
        search_brave(paper.title, settings.brave_api_key)
        for paper, _ in all_papers
    ]
    signals: list[CommunitySignal] = await asyncio.gather(*signal_tasks)

    candidates = [
        PaperCandidate(paper=paper, signal=signal, relevance_topic=topic)
        for (paper, topic), signal in zip(all_papers, signals)
    ]

    apex_context = load_apex_context()
    deps = SentinelDeps(
        settings=settings,
        candidates=candidates,
        apex_context=apex_context,
    )

    print(
        f"[News Sentinel] Running synthesis agent on {len(candidates)} candidates..."
    )
    model = _build_model(settings)
    result = await sentinel_agent.run(
        f"Analyze the {len(candidates)} candidate papers and produce the weekly digest.",
        deps=deps,
        model=model,
        usage_limits=UsageLimits(request_limit=5),
    )
    return _parse_digest(result.output)


async def research_sentinel(
    settings: Settings, initial_question: str | None = None
) -> None:
    """Unified research mode: structured synthesis + interactive follow-up."""

    apex_context = load_apex_context()
    loaded_papers: dict[str, PaperContent] = {}
    model = _build_model(settings)
    message_history: list[ModelMessage] | None = None

    if initial_question:
        print(f"[News Sentinel] Searching for papers related to: {initial_question}")
        deps = SentinelDeps(
            settings=settings,
            candidates=[],
            apex_context=apex_context,
            loaded_papers=loaded_papers,
        )
        result = await research_agent.run(
            initial_question,
            deps=deps,
            model=model,
            usage_limits=UsageLimits(request_limit=15),
        )
        print(f"\nSentinel:\n{result.output}\n")
        message_history = result.all_messages()

    print("[Type 'quit' to exit]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[News Sentinel] Goodbye.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("[News Sentinel] Goodbye.")
            break

        if not user_input:
            continue

        deps = SentinelDeps(
            settings=settings,
            candidates=[],
            apex_context=apex_context,
            loaded_papers=loaded_papers,
        )

        result = await research_agent.run(
            user_input,
            deps=deps,
            model=model,
            message_history=message_history,
            usage_limits=UsageLimits(request_limit=10),
        )

        print(f"\nSentinel:\n{result.output}\n")
        message_history = result.all_messages()


async def dry_run(settings: Settings) -> list[PaperCandidate]:
    """Fetch and display candidates without running the LLM."""

    topic_tasks = [
        search_arxiv(topic, settings.papers_per_topic)
        for topic in settings.topic_list
    ]
    topic_results = await asyncio.gather(*topic_tasks)

    seen_ids: set[str] = set()
    all_papers: list[tuple[ArxivPaper, str]] = []
    for topic, papers in zip(settings.topic_list, topic_results):
        for paper in papers:
            if paper.arxiv_id not in seen_ids:
                seen_ids.add(paper.arxiv_id)
                all_papers.append((paper, topic))

    signal_tasks = [
        search_brave(paper.title, settings.brave_api_key)
        for paper, _ in all_papers
    ]
    signals = await asyncio.gather(*signal_tasks)

    candidates = [
        PaperCandidate(paper=paper, signal=signal, relevance_topic=topic)
        for (paper, topic), signal in zip(all_papers, signals)
    ]

    return candidates
