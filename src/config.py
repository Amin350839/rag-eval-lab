from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com"  # Optional: use a local proxy if needed
    LLM_MODEL: str = "claude-3-5-sonnet-20240620"  # Default model, can be overridden
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def anthropic_api_key(self) -> str:
        return self.ANTHROPIC_API_KEY

    @property
    def anthropic_base_url(self) -> str:
        return self.ANTHROPIC_BASE_URL

    @property
    def embedding_model(self) -> str:
        return self.EMBEDDING_MODEL

    @property
    def reranker_model(self) -> str:
        return self.RERANKER_MODEL

    @property
    def chroma_persist_dir(self) -> str:
        return self.CHROMA_PERSIST_DIR

    @property
    def chunk_size(self) -> int:
        return self.CHUNK_SIZE

    @property
    def chunk_overlap(self) -> int:
        return self.CHUNK_OVERLAP

    @property
    def llm_model(self) -> str:
        return self.LLM_MODEL


settings: Settings = Settings()
