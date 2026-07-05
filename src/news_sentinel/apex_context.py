from pathlib import Path

FALLBACK_CONTEXT = """\
Apex Tech Stack Summary:
- Node.js 18+ / Express.js backend, React Native mobile
- PostgreSQL 15+ with pgvector (768-dim embeddings) + TimescaleDB
- Google Gemini API via OpenRouter, DSPy for task generation
- Single-agent + 8 atomic MCP tools (Google Workspace)
- 3-tier memory: vector (pgvector), knowledge graph (recursive CTE), time-series (TimescaleDB)
- 8-layer context assembly pipeline (Promise.all parallel)
- Regex-based routing (wants to upgrade to LLM-based)
"""


def load_apex_context(filepath: str = "Apex_techstack.md") -> str:
    """Load the Apex tech stack markdown for injection into the system prompt."""
    path = Path(filepath)
    if path.exists():
        return path.read_text(encoding="utf-8")
    return FALLBACK_CONTEXT
