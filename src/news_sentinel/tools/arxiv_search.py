import asyncio

import arxiv

from news_sentinel.models import ArxivPaper

# Human-readable topic → ArXiv advanced query syntax
TOPIC_QUERIES: dict[str, str] = {
    "multi-agent systems": (
        "cat:cs.AI AND "
        '(abs:"multi-agent" OR abs:"multi agent" OR abs:"cooperative agents")'
    ),
    "tool-use optimization": (
        "cat:cs.AI AND "
        '(abs:"tool use" OR abs:"tool calling" OR abs:"function calling" '
        'OR abs:"tool augmented")'
    ),
    "Model Context Protocol MCP": (
        "cat:cs.AI AND "
        '(abs:"model context protocol" OR abs:"MCP" OR abs:"context protocol")'
    ),
    "retrieval augmented generation RAG": (
        "cat:cs.AI AND "
        '(abs:"retrieval augmented" OR abs:"RAG" '
        'OR abs:"retrieval-augmented generation")'
    ),
}


MAX_RESULTS_CAP = 15  # ArXiv rate-limits aggressively; keep requests small


async def search_arxiv(topic: str, max_results: int = 10) -> list[ArxivPaper]:
    """Search ArXiv for recent papers on a topic.

    The arxiv library is synchronous, so we run it in an executor
    to avoid blocking the async event loop.
    """
    max_results = min(max_results, MAX_RESULTS_CAP)
    query = TOPIC_QUERIES.get(topic, f'cat:cs.AI AND abs:"{topic}"')

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    def _fetch() -> list[ArxivPaper]:
        client = arxiv.Client(
            page_size=max_results,
            delay_seconds=3.0,
            num_retries=3,
        )
        results = []
        try:
            for r in client.results(search):
                results.append(
                    ArxivPaper(
                        title=r.title,
                        authors=[a.name for a in r.authors],
                        abstract=r.summary,
                        published=r.published,
                        pdf_url=r.pdf_url,
                        arxiv_id=r.entry_id.split("/")[-1],
                        categories=r.categories,
                    )
                )
        except arxiv.HTTPError:
            pass  # Return whatever we got before the rate limit hit

        return results

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch)
