"""Project-local configuration with environment-variable override support."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SECRETS = PROJECT_ROOT / "config/secrets.toml"


def load_openai_config(path: Path = DEFAULT_SECRETS) -> tuple[str, str]:
    data = {}
    if path.exists():
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    section = data.get("openai", {})
    api_key = os.environ.get("OPENAI_API_KEY") or section.get("api_key", "")
    model = os.environ.get("OPENAI_MODEL") or section.get("model", "gpt-5.6-sol")
    if not api_key:
        raise RuntimeError(
            f"Add the API key to {path} under [openai].api_key or set OPENAI_API_KEY."
        )
    return api_key, model

