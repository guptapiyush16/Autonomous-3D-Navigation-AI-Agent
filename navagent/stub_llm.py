"""Offline scripted chat model used by the test suite and demo fallback."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class StubChatModel(BaseChatModel):
    turns: list[dict[str, Any]] = Field(default_factory=list)
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "navagent-stub"

    @classmethod
    def from_script(cls, path: str | Path) -> "StubChatModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("turns", [])
        if not isinstance(data, list):
            raise ValueError("stub script must be a JSON array of turns")
        return cls(turns=data)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "StubChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.index >= len(self.turns):
            turn: dict[str, Any] = {"content": "done"}
        else:
            turn = self.turns[self.index]
            self.index += 1
        if turn.get("raise"):
            raise RuntimeError(str(turn.get("raise")))
        tool_calls = []
        for offset, call in enumerate(turn.get("tool_calls") or []):
            tool_calls.append(
                {
                    "name": call["name"],
                    "args": call.get("args", {}),
                    "id": call.get("id") or f"call_{self.index}_{offset}",
                }
            )
        message = AIMessage(content=turn.get("content", ""), tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=message)])
