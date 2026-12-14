"""Application and pipeline configuration."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings with safe local defaults matching .env.example."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "valuehealth_er"
    postgres_user: str = "valuehealth"
    postgres_password: str = "changeme_local_only"
    database_url: str = "postgresql+psycopg://valuehealth:changeme_local_only@localhost:5433/valuehealth_er"

    api_host: str = "0.0.0.0"
    api_port: int = 8008

    data_seed: int = 42
    model_version: str = "v0.1.0-baseline"
    schema_version: str = "001"
    tau_cand: float = 0.20
    tau_merge: float = 0.55
    tau_review_low: float = 0.35
    tau_review_high: float = 0.70
    max_comp_size: int = 150
    max_cluster_size: int = 20


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
