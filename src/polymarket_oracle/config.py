"""Project-local configuration for LM Studio and controlled web retrieval."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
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


# Registered once at startup, before any extraction worker is created.
_stage_models: tuple[dspy.LM | None, dspy.LM | None] = (None, None)


def get_stage_models() -> tuple[dspy.LM | None, dspy.LM | None]:
    """Return the optional fast LM and default reasoning LM, in that order."""
    return _stage_models


def env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    if value.strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if value.strip().lower() in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (0 or 1)")


def _make_lm(cfg: LMStudioConfig) -> dspy.LM:
    model = f"openai/{cfg.model}"
    return dspy.LM(
        model, api_base=cfg.base_url, api_key=cfg.api_key,
        model_type="chat", temperature=cfg.temperature,
        max_tokens=cfg.max_tokens, cache=env_flag("ORACLE_LM_CACHE", False),
    )


def configure_dspy_lmstudio(path: Path = DEFAULT_SECRETS) -> tuple[dspy.LM, LMStudioConfig]:
    """Configure global resolver LM and register optional fast stage LM.

    Preserves the original return contract for scripts and optimize_resolver.
    Without LM_STUDIO_FAST_MODEL the oracle remains single-model.
    """
    global _stage_models
    base = load_lmstudio_config(path)
    reasoning_cfg = replace(
        base,
        model=os.getenv("LM_STUDIO_REASONING_MODEL") or base.model,
        max_tokens=int(os.getenv("LM_STUDIO_REASONING_MAX_TOKENS", str(base.max_tokens))),
    )
    reasoning_lm = _make_lm(reasoning_cfg)
    fast_id = os.getenv("LM_STUDIO_FAST_MODEL", "").strip()
    fast_lm = None
    if fast_id:
        fast_cfg = replace(
            base, model=fast_id,
            base_url=os.getenv("LM_STUDIO_FAST_BASE_URL", base.base_url).rstrip("/"),
            max_tokens=int(os.getenv("LM_STUDIO_FAST_MAX_TOKENS", "1536")),
            temperature=float(os.getenv("LM_STUDIO_FAST_TEMPERATURE", "0.0")),
        )
        fast_lm = _make_lm(fast_cfg)
    dspy.configure(lm=reasoning_lm, adapter=dspy.JSONAdapter(), track_usage=True)
    _stage_models = (fast_lm, reasoning_lm)
    print(f"[models] resolver={reasoning_cfg.model}; fast={fast_id or '(single-model mode)'}", flush=True)
    return reasoning_lm, reasoning_cfg
