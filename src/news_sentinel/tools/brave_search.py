import httpx

from news_sentinel.models import CommunitySignal

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


async def search_brave(paper_title: str, api_key: str) -> CommunitySignal:
    """Query Brave Search for community discussion of a paper.

    Searches for the paper title to find blog posts, tweets, HN discussions,
    Reddit threads — anything that indicates community interest.
    """
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": api_key,
    }
    params = {
        "q": f'"{paper_title}" (arxiv OR paper OR research)',
        "count": 10,
        "freshness": "pm",  # past month
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                BRAVE_SEARCH_URL, headers=headers, params=params
            )
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, httpx.TimeoutException):
        return CommunitySignal(
            mention_count=0,
            top_sources=[],
            summary="Brave Search unavailable — skipping community signal.",
        )

    web_results = data.get("web", {}).get("results", [])
    top_sources = [r.get("url", "") for r in web_results[:5]]
    descriptions = [r.get("description", "") for r in web_results[:5]]

    return CommunitySignal(
        mention_count=len(web_results),
        top_sources=top_sources,
        summary=" | ".join(descriptions[:3]) if descriptions else "No community discussion found.",
    )
