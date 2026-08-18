from __future__ import annotations

import json

from workchestra.llm.models import ChatMessage


class ShortTermContextManager:
    """Deterministically compresses old ReAct turns into a bounded stage summary."""

    def __init__(
        self, *, max_characters: int = 24_000, recent_messages: int = 6,
        summary_characters: int = 4_000,
    ) -> None:
        self.max_characters = max_characters
        self.recent_messages = recent_messages
        self.summary_characters = summary_characters
        self.compression_count = 0

    def compact(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if sum(self._message_size(message) for message in messages) <= self.max_characters:
            return messages
        preserved = messages[:2]
        recent_start = max(2, len(messages) - self.recent_messages)
        # A tool response is only valid immediately after the assistant message
        # that declared its tool_call_id. Move the boundary back to preserve the
        # entire assistant + tool response group.
        while recent_start > 2 and messages[recent_start].role == "tool":
            recent_start -= 1
        old = messages[2:recent_start]
        if not old:
            return messages
        lines = []
        for message in old:
            content = " ".join((message.content or "").split())
            calls = ", ".join(call.name for call in message.tool_calls)
            detail = content or (f"tool calls: {calls}" if calls else "empty")
            lines.append(f"{message.role}: {detail}")
        summary = "\n".join(lines)
        if len(summary) > self.summary_characters:
            summary = summary[: self.summary_characters - 1] + "…"
        self.compression_count += 1
        stage = ChatMessage(
            role="system",
            content=f"Stage summary #{self.compression_count}:\n{summary}",
        )
        return [*preserved, stage, *messages[recent_start:]]

    @staticmethod
    def _message_size(message: ChatMessage) -> int:
        size = len(message.content or "") + len(message.reasoning_content or "")
        for call in message.tool_calls:
            size += len(call.id) + len(call.name)
            size += len(json.dumps(call.arguments, ensure_ascii=False, default=str))
        return size
