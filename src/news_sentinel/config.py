from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM (OpenRouter)
    openrouter_api_key: str
    model_name: str = "google/gemini-2.5-flash"

    # Brave Search
    brave_api_key: str

    # Agent behavior
    papers_per_topic: int = 10
    final_paper_count: int = 5
    output_dir: str = "output"

    # ArXiv search topics (pipe-delimited for env var simplicity)
    topics: str = (
        "multi-agent systems"
        "|tool-use optimization"
        "|Model Context Protocol MCP"
        "|retrieval augmented generation RAG"
    )

    @property
    def topic_list(self) -> list[str]:
        return [t.strip() for t in self.topics.split("|")]
