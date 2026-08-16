"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: SecretStr = Field(..., validation_alias="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4o", validation_alias="OPENAI_MODEL")

    # Storage
    database_url: PostgresDsn = Field(..., validation_alias="DATABASE_URL")
    redis_url: RedisDsn = Field(..., validation_alias="REDIS_URL")

    # MCP
    mcp_server_url: str = Field(..., validation_alias="MCP_SERVER_URL")
    mcp_server_token: SecretStr | None = Field(None, validation_alias="MCP_SERVER_TOKEN")

    # Tool Auth
    bloomberg_api_key: SecretStr | None = Field(None, validation_alias="BLOOMBERG_API_KEY")
    alpha_vantage_api_key: SecretStr | None = Field(None, validation_alias="ALPHA_VANTAGE_API_KEY")
    trading_api_key: SecretStr | None = Field(None, validation_alias="TRADING_API_KEY")
    trading_api_secret: SecretStr | None = Field(None, validation_alias="TRADING_API_SECRET")

    # App
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        "INFO", validation_alias="LOG_LEVEL"
    )
    environment: Literal["development", "staging", "production"] = Field(
        "development", validation_alias="ENVIRONMENT"
    )


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()
