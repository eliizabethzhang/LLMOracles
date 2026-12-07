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
    exa_api_key: str = ""


def _read_toml(path: Path) -> dict:
    if path.exists():
        with path.open("rb") as handle:
            return tomllib.load(handle)
    return {}


def _apply_runtime_settings(data: dict) -> None:
    """Load optional [runtime] values, while preserving shell overrides."""
    runtime = data.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("[runtime] in secrets.toml must be a TOML table")
    for name, value in runtime.items():
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"[runtime] setting {name!r} must be a scalar")
        os.environ.setdefault(name.upper(), str(value))


def load_lmstudio_config(path: Path = DEFAULT_SECRETS) -> LMStudioConfig:
    data = _read_toml(path)
    _apply_runtime_settings(data)
    section = data.get("lm_studio", {})
    return LMStudioConfig(
        base_url=os.environ.get("LM_STUDIO_BASE_URL", section.get("base_url", "http://127.0.0.1:1234/v1")).rstrip("/"),
        model=os.environ.get("LM_STUDIO_MODEL", section.get("model", "local-model")),
        api_key=os.environ.get("LM_STUDIO_API_KEY", section.get("api_key", "lm-studio")),
        temperature=float(os.environ.get("LM_STUDIO_TEMPERATURE", section.get("temperature", 0.0))),
        max_tokens=int(os.environ.get("LM_STUDIO_MAX_TOKENS", section.get("max_tokens", 4096))),
    )


def load_search_config(path: Path = DEFAULT_SECRETS) -> SearchConfig:
    data = _read_toml(path)
    _apply_runtime_settings(data)
    section = data.get("search", {})
    return SearchConfig(
        provider=os.environ.get("ORACLE_SEARCH_PROVIDER", section.get("provider", "altra_compatible")),
        searxng_url=os.environ.get("SEARXNG_URL", section.get("searxng_url", "")).rstrip("/"),
        serper_api_key=os.environ.get("SERPER_API_KEY", section.get("serper_api_key", "")),
        exa_api_key=os.environ.get("EXA_API_KEY", section.get("exa_api_key", "")),
    )


# The oracle uses one configured model for every stage.
_configured_lm: dspy.LM | None = None


def get_configured_lm() -> dspy.LM | None:
    return _configured_lm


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
    """Configure the one LM Studio model used by every oracle stage."""
    global _configured_lm
    config = load_lmstudio_config(path)
    _configured_lm = _make_lm(config)
    dspy.configure(lm=_configured_lm, adapter=dspy.JSONAdapter(), track_usage=True)
    print(f"[model] all stages={config.model}", flush=True)
    return _configured_lm, config
