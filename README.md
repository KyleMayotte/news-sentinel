# News Sentinel

## Why this exists

Research papers are the source of truth behind every AI technique — but most people never read them. They read blog posts, Twitter threads, and marketing recaps that dilute the core message. Meanwhile, hundreds of papers drop on ArXiv every week and the signal-to-noise ratio is brutal.

News Sentinel cuts through that. It finds high-signal ArXiv papers on the topics you care about, filters out marketing fluff, surveys, and opinion pieces, and synthesizes each paper into a 5-minute read that answers:

1. **What problem is this addressing?**
2. **What is the result?**
3. **How can I apply this** — both broadly and specifically to your tech stack?

## What it is

A local Python tool powered by:

- **ArXiv API** — searches for recent papers across your configured topics
- **Brave Search API** — checks community signal (Reddit, HN, blogs) to surface papers people are actually discussing
- **PydanticAI agent** — sends all candidates to an LLM (Gemini 2.5 Flash via OpenRouter) which applies a quality filter, selects the best papers, and synthesizes each one into a structured digest
- **Your tech stack context** — reads `Apex_techstack.md` so every paper includes specific recommendations for your architecture

Two interfaces: **CLI** for automation and quick use, **Streamlit web app** for interactive research.

## Setup

```bash
# Install dependencies
uv sync

# Create your env file with API keys
cp .env.example .env
```

Add your real keys to `.env`:

```
OPENROUTER_API_KEY=sk-or-...
BRAVE_API_KEY=BSA...
```

## Web App (Streamlit)

```bash
streamlit run src/news_sentinel/app.py
```

Opens in your browser at `localhost:8501`. Two modes:

- **Digest** — generate the weekly digest, rendered in-browser with a download button
- **Research** — find papers with structured synthesis, then go deep: ask follow-ups, read full PDFs, compare papers side by side

The sidebar lets you adjust paper count and shows your current topics and loaded papers.

## CLI Usage

### Weekly digest (default)

Pre-fetches ~35 papers across all topics, picks the top 5, synthesizes them.

```bash
news-sentinel
```

### Research mode

Find papers, get structured synthesis, then stay in conversation for follow-ups, deep dives, and comparisons.

```bash
# Start with a question — synthesizes papers, then enters interactive mode
news-sentinel --ask "How do I reduce latency in multi-hop RAG pipelines?"

# Start interactive mode directly (no initial question)
news-sentinel --ask
```

After the initial synthesis, you can:
- Ask follow-up questions about any paper
- Request the agent to read the full PDF and dive into specific sections
- Find related or contradicting papers (synthesized in the same format)
- Compare papers side by side

### Other options

```bash
# Fewer papers (cheaper test)
news-sentinel --papers 2

# Just see what papers it finds, no LLM cost
news-sentinel --dry-run

# Custom output directory
news-sentinel --output-dir ./reports
```

Digest output lands in `output/digest-YYYY-MM-DD.md`.

## How it works

### Digest mode (default)

```
1. ArXiv fetch        4 topics x 10 papers each (concurrent)
2. Deduplicate        ~35 unique papers by ArXiv ID
3. Brave signal       1 search per paper (concurrent) — community buzz check
4. LLM synthesis      Single call: all candidates + quality filter + your tech stack
5. Render             Structured markdown in your locked-in format
```

### Research mode (--ask)

```
1. Agent searches     ArXiv queries based on your question (multiple angles)
2. Community signal   Brave Search checks on promising papers
3. Synthesis          Structured markdown for each selected paper
4. Interactive loop   Follow-ups, PDF deep dives, comparisons
```

The agent downloads full PDFs on demand using hierarchical summarization — section overviews first (~500 tokens/paper), full sections only when you ask (~2-5k each). This keeps token costs low while giving you access to the complete paper.

## Output format

Each paper is synthesized into:

```markdown
## [Paper Title](pdf_url)
---
**What's the problem?**
1-2 punchy sentences

**What's the result?**
Core finding with key mechanisms

**Why does this work? (math)**
Big-O, complexity analysis, or technical reasoning

**How do I apply it?**
Broad application to any system

**How do I apply it to Apex?**
Specific recommendations referencing your stack by name
```

## Configuration

Topics are configurable via `.env`:

```
TOPICS=multi-agent systems|tool-use optimization|Model Context Protocol MCP|retrieval augmented generation RAG
```

## Files

| File | Purpose |
|------|---------|
| `src/news_sentinel/app.py` | Streamlit web app (Digest + Research modes) |
| `src/news_sentinel/agent.py` | PydanticAI agents + orchestration (digest + research) |
| `src/news_sentinel/models.py` | Pydantic models (ArxivPaper → PaperContent → WeeklyDigest) |
| `src/news_sentinel/tools/arxiv_search.py` | ArXiv API with topic→query mapping |
| `src/news_sentinel/tools/brave_search.py` | Brave Search community signal |
| `src/news_sentinel/tools/pdf_reader.py` | PDF download + text extraction + section splitting |
| `src/news_sentinel/config.py` | Typed settings from env vars (pydantic-settings) |
| `src/news_sentinel/renderer.py` | WeeklyDigest → markdown file |
| `src/news_sentinel/cli.py` | CLI with `--ask`, `--dry-run`, `--papers`, `--output-dir` |
| `src/news_sentinel/apex_context.py` | Loads Apex tech stack for contextual recommendations |
