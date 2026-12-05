"""Application settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration read from environment variables, .env and .env.local."""

    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    chroma_persist_directory: str = "./data/database.sqlite"
    docs_directory: str = "./data/sample_docs"
    internal_api_key: str = ""
    max_upload_bytes: int = 1_000_000

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
