import re
import tempfile

import httpx
import pymupdf

from news_sentinel.models import PaperContent, PaperSection

# Patterns that indicate a section header in ArXiv papers
SECTION_PATTERN = re.compile(
    r"^(?:"
    r"Abstract|"
    r"(?:\d+\.?\s+[A-Z][\w\s:—\-]+)|"  # "1. Introduction", "3 Methodology"
    r"(?:[A-Z][a-z]+ \d+\.?\s+[A-Z][\w\s:—\-]+)|"  # "Appendix A. ..."
    r"References|"
    r"Acknowledgments?|"
    r"Conclusion"
    r")\s*$",
    re.MULTILINE,
)


def _get_preview(text: str, sentences: int = 3) -> str:
    """Extract the first N sentences from text as a preview."""
    # Split on sentence boundaries
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    preview = " ".join(parts[:sentences])
    if len(preview) > 500:
        preview = preview[:500] + "..."
    return preview


def _split_into_sections(full_text: str) -> list[PaperSection]:
    """Split extracted PDF text into sections based on header detection."""
    matches = list(SECTION_PATTERN.finditer(full_text))

    if not matches:
        # No sections detected — return entire text as one section
        return [
            PaperSection(
                title="Full Paper",
                preview=_get_preview(full_text),
                full_text=full_text,
            )
        ]

    sections: list[PaperSection] = []

    # Text before first section header
    preamble = full_text[: matches[0].start()].strip()
    if preamble:
        sections.append(
            PaperSection(
                title="Preamble",
                preview=_get_preview(preamble),
                full_text=preamble,
            )
        )

    for i, match in enumerate(matches):
        title = match.group(0).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        body = full_text[start:end].strip()

        if body:
            sections.append(
                PaperSection(
                    title=title,
                    preview=_get_preview(body),
                    full_text=body,
                )
            )

    return sections


async def download_and_extract(
    pdf_url: str, arxiv_id: str = "", title: str = ""
) -> PaperContent:
    """Download an ArXiv PDF and extract structured text with sections."""
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        response = await client.get(pdf_url)
        response.raise_for_status()
        pdf_bytes = response.content

    # Write to temp file and extract with pymupdf
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()

        doc = pymupdf.open(tmp.name)
        full_text = ""
        for page in doc:
            full_text += page.get_text() + "\n"
        doc.close()

    sections = _split_into_sections(full_text)

    return PaperContent(
        arxiv_id=arxiv_id,
        title=title,
        pdf_url=pdf_url,
        sections=sections,
    )
