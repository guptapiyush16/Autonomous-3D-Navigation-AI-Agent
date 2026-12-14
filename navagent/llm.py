"""LLM provider factory. LLM_PROVIDER is the single switch."""
from __future__ import annotations

import time
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from .config import Settings
from .events import EventLogger
from .models import NavError
from .stub_llm import StubChatModel


class LLMConfigError(NavError):
    pass


class LLMError(NavError):
    pass


def build_model(settings: Settings) -> BaseChatModel:
    if settings.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_ctx=8192,
            num_predict=768,
        )
    if settings.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key or "not-needed",
            temperature=0,
        )
    if settings.provider == "stub":
        if not settings.stub_script:
            raise LLMConfigError(
                "LLM_PROVIDER=stub requires NAV_STUB_SCRIPT=/path/to/script.json"
            )
        return StubChatModel.from_script(settings.stub_script)
    raise LLMConfigError(f"unsupported LLM_PROVIDER {settings.provider!r}")


def invoke_with_retries(
    model: BaseChatModel,
    messages: Sequence[BaseMessage],
    settings: Settings,
    events: EventLogger,
    retries: int = 3,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        if settings.simulate_llm_failure > 0:
            settings.simulate_llm_failure -= 1
            last_error = RuntimeError("simulated LLM failure")
        else:
            try:
                return model.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - provider errors vary
                last_error = exc
        events.log(
            "llm_retry",
            attempt=attempt + 1,
            error=str(last_error),
            will_retry=attempt < retries,
        )
        if attempt < retries:
            time.sleep(min(0.05 * (2**attempt), 0.4))
    raise LLMError(f"LLM failed after {retries + 1} attempts: {last_error}")
