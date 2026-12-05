"""Project-local configuration for LM Studio and controlled web retrieval."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

import dspy


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SECRETS = PROJECT_ROOT / "config/secrets.toml"


@dataclass(frozen=True)
class LMStudioConfig:
    base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "local-model"
    api_key: str = "lm-studio"
    temperature: float = 0.0
    max_tokens: int = 4096


@dataclass(frozen=True)
class SearchConfig:
    provider: str = "altra_compatible"
    searxng_url: str = ""
    serper_api_key: str = ""


def _read_toml(path: Path) -> dict:
    if path.exists():
        with path.open("rb") as handle:
            return tomllib.load(handle)
    return {}


def load_lmstudio_config(path: Path = DEFAULT_SECRETS) -> LMStudioConfig:
    section = _read_toml(path).get("lm_studio", {})
    return LMStudioConfig(
        base_url=os.environ.get("LM_STUDIO_BASE_URL", section.get("base_url", "http://127.0.0.1:1234/v1")).rstrip("/"),
        model=os.environ.get("LM_STUDIO_MODEL", section.get("model", "local-model")),
        api_key=os.environ.get("LM_STUDIO_API_KEY", section.get("api_key", "lm-studio")),
        temperature=float(os.environ.get("LM_STUDIO_TEMPERATURE", section.get("temperature", 0.0))),
        max_tokens=int(os.environ.get("LM_STUDIO_MAX_TOKENS", section.get("max_tokens", 4096))),
    )


def load_search_config(path: Path = DEFAULT_SECRETS) -> SearchConfig:
    section = _read_toml(path).get("search", {})
    return SearchConfig(
        provider=os.environ.get("ORACLE_SEARCH_PROVIDER", section.get("provider", "altra_compatible")),
        searxng_url=os.environ.get("SEARXNG_URL", section.get("searxng_url", "")).rstrip("/"),
        serper_api_key=os.environ.get("SERPER_API_KEY", section.get("serper_api_key", "")),
    )


def configure_dspy_lmstudio(path: Path = DEFAULT_SECRETS) -> tuple[dspy.LM, LMStudioConfig]:
    """Configure DSPy for LM Studio's OpenAI-compatible chat endpoint."""
    config = load_lmstudio_config(path)
    lm = dspy.LM(
        f"openai/{config.model}", api_base=config.base_url,
        api_key=config.api_key, model_type="chat",
        temperature=config.temperature, max_tokens=config.max_tokens,
        cache=False,
    )
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter(), track_usage=True)
    # dspy.configure(lm=lm, adapter=dspy.ChatAdapter(), track_usage=True)
    return lm, config

