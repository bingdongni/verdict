"""Global configuration loaded from environment variables and .env files.

All hard-coded values are overridable via ``VERDICT_*`` env vars or by
instantiating ``VerdictSettings`` with explicit keyword arguments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """LLM provider connection parameters."""

    model_config = SettingsConfigDict(env_prefix="VERDICT_LLM_")

    default_model: str = Field(
        default="openai/gpt-4o",
        description="Default model identifier passed to litellm.",
    )
    fallback_model: str = Field(
        default="openai/gpt-4o-mini",
        description="Fallback model used when the primary fails.",
    )
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=64, le=128_000)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay: float = Field(
        default=1.0,
        gt=0,
        description="Base delay in seconds for exponential backoff.",
    )
    token_budget_per_session: int = Field(
        default=500_000,
        ge=1000,
        description="Hard ceiling on total tokens consumed in one Tribunal session.",
    )
    api_base: str | None = Field(
        default=None,
        description="Override the LLM provider base URL (for proxies or local servers).",
    )


class SearchSettings(BaseSettings):
    """MCTS search parameters."""

    model_config = SettingsConfigDict(env_prefix="VERDICT_SEARCH_")

    default_simulations: int = Field(default=500, ge=10, le=100_000)
    exploration_weight: float = Field(default=1.41, gt=0)
    max_depth: int = Field(default=15, ge=1, le=100)
    time_limit_seconds: float = Field(default=60.0, gt=0)
    parallel_evaluations: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Number of leaf nodes evaluated concurrently.",
    )


class AuditSettings(BaseSettings):
    """Audit trail storage parameters."""

    model_config = SettingsConfigDict(env_prefix="VERDICT_AUDIT_")

    storage_backend: Literal["sqlite", "json", "memory"] = "sqlite"
    db_path: Path = Field(default=Path("verdict_audit.db"))
    json_dir: Path = Field(default=Path("verdict_audit"))
    retention_days: int = Field(default=90, ge=1)
    buffer_size: int = Field(
        default=256,
        ge=1,
        description="Events are flushed to storage once the in-memory buffer reaches this size.",
    )


class ProtocolSettings(BaseSettings):
    """Default parameters for deliberation protocols."""

    model_config = SettingsConfigDict(env_prefix="VERDICT_PROTOCOL_")

    default_max_rounds: int = Field(default=5, ge=1, le=50)
    convergence_threshold: float = Field(default=0.05, gt=0, lt=1.0)
    agent_timeout_seconds: float = Field(default=60.0, gt=0)
    require_evidence: bool = Field(default=True)


class VerdictSettings(BaseSettings):
    """Top-level configuration aggregating all sub-sections.

    Settings are resolved in priority order:
    1. Explicit constructor kwargs
    2. Environment variables (``VERDICT_*``)
    3. ``.env`` file in the working directory
    4. Defaults defined above
    """

    model_config = SettingsConfigDict(
        env_prefix="VERDICT_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "console"
    session_timeout_seconds: float = Field(default=600.0, gt=0)

    llm: LLMSettings = Field(default_factory=LLMSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    audit: AuditSettings = Field(default_factory=AuditSettings)
    protocol: ProtocolSettings = Field(default_factory=ProtocolSettings)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        return v.upper()


_global_settings: VerdictSettings | None = None


def get_settings() -> VerdictSettings:
    """Return the cached global settings singleton.

    The instance is created on first access and reused afterwards.
    Call ``reset_settings`` in tests to force re-creation.
    """
    global _global_settings  # noqa: PLW0603
    if _global_settings is None:
        _global_settings = VerdictSettings()
    return _global_settings


def reset_settings() -> None:
    """Discard the cached settings so the next ``get_settings`` re-reads env."""
    global _global_settings  # noqa: PLW0603
    _global_settings = None
