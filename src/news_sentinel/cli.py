import argparse
import asyncio

from news_sentinel.agent import dry_run, research_sentinel, run_sentinel
from news_sentinel.config import Settings
from news_sentinel.renderer import render_digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="news-sentinel",
        description="Find high-signal ArXiv papers and synthesize actionable digests.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory (default: output/)",
    )
    parser.add_argument(
        "--papers",
        type=int,
        default=None,
        help="Number of papers in final digest (default: 5)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch papers and show candidates without running the agent.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        nargs="?",
        const="",
        default=None,
        help='Research mode: find papers, synthesize, then interactive follow-up. '
        'e.g. --ask "How do I reduce latency in multi-hop RAG?"',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    settings = Settings()
    if args.output_dir:
        settings.output_dir = args.output_dir
    if args.papers:
        settings.final_paper_count = args.papers

    if args.ask is not None:
        initial_question = args.ask if args.ask else None
        print("[News Sentinel] Research mode")
        print(f"[News Sentinel] Model: {settings.model_name} (via OpenRouter)")
        asyncio.run(research_sentinel(settings, initial_question=initial_question))
        return

    if args.dry_run:
        print("[News Sentinel] DRY RUN — fetching candidates only.")
        print(f"[News Sentinel] Topics: {settings.topic_list}")
        candidates = asyncio.run(dry_run(settings))
        print(f"\n{'='*80}")
        print(f"Found {len(candidates)} candidate papers:\n")
        for i, c in enumerate(candidates, 1):
            print(f"  {i}. [{c.relevance_topic}] {c.paper.title}")
            print(f"     Published: {c.paper.published.strftime('%Y-%m-%d')}")
            print(f"     Signal: {c.signal.mention_count} mentions")
            print(f"     PDF: {c.paper.pdf_url}")
            print()
        return

    print("[News Sentinel] Starting digest generation...")
    print(f"[News Sentinel] Topics: {settings.topic_list}")
    print(f"[News Sentinel] Model: {settings.model_name} (via OpenRouter)")

    digest = asyncio.run(run_sentinel(settings))

    filepath = render_digest(digest, settings.output_dir)
    print(f"\n[News Sentinel] Digest written to: {filepath.resolve()}")
    print(f"[News Sentinel] {len(digest.papers)} papers synthesized.")


if __name__ == "__main__":
    main()
