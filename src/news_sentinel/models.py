from datetime import datetime

from pydantic import BaseModel, Field


class ArxivPaper(BaseModel):
    """Raw paper metadata from ArXiv API."""

    title: str
    authors: list[str]
    abstract: str
    published: datetime
    pdf_url: str
    arxiv_id: str
    categories: list[str]


class CommunitySignal(BaseModel):
    """Brave Search signal for a paper."""

    mention_count: int = 0
    top_sources: list[str] = Field(default_factory=list)
    summary: str = ""


class PaperCandidate(BaseModel):
    """ArXiv paper enriched with community signal."""

    paper: ArxivPaper
    signal: CommunitySignal
    relevance_topic: str


class PaperSynthesis(BaseModel):
    """Agent structured output for a single paper — maps 1:1 to digest markdown."""

    title: str
    pdf_url: str
    problem: str = Field(description="1-2 punchy sentences on the bottleneck/gap")
    result: str = Field(description="Core finding/solution with key mechanisms")
    why_it_works: str = Field(
        description="Big-O notation, complexity analysis, or technical reasoning"
    )
    general_application: str = Field(
        description="How to apply this broadly to anything you build"
    )
    apex_application: str = Field(
        description="Specific recommendations for the Apex tech stack"
    )


class PaperSection(BaseModel):
    """A single section extracted from a PDF."""

    title: str
    preview: str  # first 2-3 sentences
    full_text: str


class PaperContent(BaseModel):
    """Full paper content extracted from PDF, split into sections."""

    arxiv_id: str
    title: str
    pdf_url: str
    sections: list[PaperSection]


class WeeklyDigest(BaseModel):
    """Agent final output: a complete weekly digest."""

    week_of: str
    papers: list[PaperSynthesis]
    executive_summary: str = Field(
        description="3-4 sentence overview of this week's themes"
    )
