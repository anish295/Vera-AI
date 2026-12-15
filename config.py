"""Runtime configuration for Vera AI Challenge bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

_DEFAULT_SUBMITTED_AT = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Settings:
    team_name: str
    team_members: tuple[str, ...]
    contact_email: str
    version: str
    submitted_at: str
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_timeout_seconds: float
    db_path: str
    max_actions_per_tick: int
    max_context_bytes: int
    tick_concurrency: int


def get_settings() -> Settings:
    """Return current runtime settings evaluated from environment."""
    return Settings(
        team_name=os.getenv("VERA_TEAM_NAME", "Vera-AI-Anish"),
        team_members=tuple(
            m.strip()
            for m in os.getenv("VERA_TEAM_MEMBERS", "Anish").split(",")
            if m.strip()
        ),
        contact_email=os.getenv("VERA_CONTACT_EMAIL", "K.anish9461@gmail.com"),
        version=os.getenv("VERA_VERSION", "1.0.0"),
        submitted_at=os.getenv("VERA_SUBMITTED_AT", _DEFAULT_SUBMITTED_AT),
        llm_provider=os.getenv("LLM_PROVIDER", "none").strip().lower(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "8.0")),
        db_path=os.getenv("VERA_DB_PATH", "./vera_state.db"),
        max_actions_per_tick=20,
        max_context_bytes=500 * 1024,
        tick_concurrency=int(os.getenv("VERA_TICK_CONCURRENCY", "3")),
    )


def active_model_label(settings: Settings | None = None) -> str:
    """Human-readable model identifier for /v1/metadata without leaking secrets."""
    cfg = settings or get_settings()
    if cfg.llm_provider in {"", "none"} or not cfg.llm_api_key:
        return "hybrid-rule-composer-v1 (deterministic fallback)"
    default_models = {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-haiku-latest",
        "groq": "openai/gpt-oss-120b",
        "deepseek": "deepseek-chat",
        "openrouter": "openai/gpt-4o-mini",
    }
    model = cfg.llm_model or default_models.get(cfg.llm_provider, cfg.llm_provider)
    return f"{cfg.llm_provider}:{model} + deterministic-fallback"
