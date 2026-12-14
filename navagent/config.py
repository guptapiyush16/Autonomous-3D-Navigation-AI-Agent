"""Configuration. One setting selects the LLM provider."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

VALID_PROVIDERS = ("ollama", "openai", "stub")


@dataclass
class Settings:
    provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    stub_script: str | None = None
    log_dir: str = "logs"
    seed: int = 7
    simulate_tool_failure: dict[str, int] = field(default_factory=dict)
    simulate_llm_failure: int = 0
    # Visualizer settings
    visualizer_enabled: bool = True
    visualizer_url: str = "http://127.0.0.1:8080"

    def describe(self) -> dict[str, object]:
        if self.provider == "ollama":
            model = self.ollama_model
            base = self.ollama_base_url
        elif self.provider == "openai":
            model = self.openai_model
            base = self.openai_base_url or "https://api.openai.com/v1"
        else:
            model = "stub"
            base = None
        return {"provider": self.provider, "model": model, "base_url": base}


def _parse_failures(value: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, raw_count = part.partition(":")
        try:
            count = int(raw_count)
        except ValueError:
            continue
        if name.strip() and count > 0:
            result[name.strip()] = count
    return result


def load_settings(env_file: str | None = None) -> Settings:
    if env_file:
        load_dotenv(env_file, override=False)
    else:
        load_dotenv(find_dotenv(usecwd=True), override=False)

    provider = (os.getenv("LLM_PROVIDER") or "ollama").strip().lower()
    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {VALID_PROVIDERS}, got {provider!r}"
        )
    try:
        seed = int(os.getenv("NAV_SEED") or "7")
    except ValueError:
        seed = 7
    try:
        simulate_llm = int(os.getenv("NAV_SIMULATE_LLM_FAILURE") or "0")
    except ValueError:
        simulate_llm = 0

    return Settings(
        provider=provider,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434",
        ollama_model=os.getenv("OLLAMA_MODEL") or "qwen2.5:7b",
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        openai_model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        stub_script=os.getenv("NAV_STUB_SCRIPT") or None,
        log_dir=os.getenv("NAV_LOG_DIR") or "logs",
        seed=seed,
        simulate_tool_failure=_parse_failures(
            os.getenv("NAV_SIMULATE_TOOL_FAILURE") or ""
        ),
        simulate_llm_failure=max(0, simulate_llm),
        visualizer_enabled=os.getenv("NAV_VISUALIZER_ENABLED", "true").lower() != "false",
        visualizer_url=os.getenv("NAV_VISUALIZER_URL") or "http://127.0.0.1:8080",
    )


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
