from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

import httpx

from workchestra.llm.base import LLMProvider
from workchestra.llm.models import ChatMessage, LLMResponse, ToolCall, ToolDefinition


class LLMHTTPError(RuntimeError):
    """A sanitized provider error that never includes request headers or API keys."""


class LLMTransportError(RuntimeError):
    """A sanitized error raised after transient transport retries are exhausted."""


class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 120,
        client: httpx.AsyncClient | None = None,
        max_transport_retries: int = 2,
        retry_backoff: float = 0.5,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client
        if max_transport_retries < 0:
            raise ValueError("max_transport_retries must not be negative")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must not be negative")
        self.max_transport_retries = max_transport_retries
        self.retry_backoff = retry_backoff

    @classmethod
    def from_env(cls) -> OpenAICompatibleProvider:
        _load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", "")
        if not api_key or not model:
            _load_dotenv(_project_dotenv_path())
            api_key = os.getenv("OPENAI_API_KEY", "")
            model = os.getenv("OPENAI_MODEL", "")
        if not api_key or not model:
            raise ValueError("OPENAI_API_KEY and OPENAI_MODEL are required")
        return cls(
            api_key=api_key,
            model=model,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )

    @classmethod
    def from_deepseek_env(cls) -> OpenAICompatibleProvider:
        _load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            _load_dotenv(_project_dotenv_path())
            api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY or OPENAI_API_KEY is required")
        return cls(
            api_key=api_key,
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        )

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        message_payloads = [self._message_payload(message) for message in messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": message_payloads,
        }
        if response_format is not None:
            compatible_format = self._compatible_response_format(response_format)
            payload["response_format"] = compatible_format
            if (
                response_format.get("type") == "json_schema"
                and compatible_format.get("type") == "json_object"
            ):
                schema = response_format.get("json_schema", {}).get("schema", {})
                message_payloads.append({
                    "role": "user",
                    "content": (
                        "Return JSON matching this JSON Schema exactly. Do not add fields "
                        "that the schema does not allow:\n"
                        + json.dumps(schema, ensure_ascii=False)
                    ),
                })
        return await self._complete(payload)

    async def tool_call(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._message_payload(message) for message in messages],
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in tools
            ]
            payload["tool_choice"] = "auto"
        return await self._complete(payload)

    async def _complete(self, payload: dict[str, Any]) -> LLMResponse:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self._client is not None:
            response = await self._post_with_retry(self._client, payload, headers)
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await self._post_with_retry(client, payload, headers)
        if response.is_error:
            detail = "request rejected"
            try:
                error_payload = response.json().get("error", {})
                detail = str(error_payload.get("message") or error_payload.get("type") or detail)
            except (ValueError, AttributeError):
                pass
            raise LLMHTTPError(f"LLM API returned HTTP {response.status_code}: {detail}")
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        calls = [
            ToolCall(
                id=call["id"],
                name=call["function"]["name"],
                arguments=json.loads(call["function"].get("arguments") or "{}"),
            )
            for call in message.get("tool_calls", [])
        ]
        return LLMResponse(
            content=message.get("content"),
            reasoning_content=message.get("reasoning_content"),
            tool_calls=calls,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model"),
            usage=data.get("usage") or {},
        )

    async def _post_with_retry(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> httpx.Response:
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_transport_retries + 1):
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.TransportError as error:
                if attempt >= self.max_transport_retries:
                    raise LLMTransportError(
                        "LLM transport failed after "
                        f"{attempt + 1} attempts: {type(error).__name__}"
                    ) from error
                await asyncio.sleep(self.retry_backoff * (2**attempt))
                continue
            if (
                response.status_code == 429 or response.status_code >= 500
            ) and attempt < self.max_transport_retries:
                retry_after = response.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after is not None else None
                except ValueError:
                    delay = None
                await asyncio.sleep(
                    min(delay, 30.0)
                    if delay is not None
                    else self.retry_backoff * (2**attempt)
                )
                continue
            return response
        raise AssertionError("retry loop must return or raise")

    def _compatible_response_format(
        self, response_format: dict[str, Any]
    ) -> dict[str, Any]:
        hostname = (urlparse(self.base_url).hostname or "").lower()
        if (
            response_format.get("type") == "json_schema"
            and (hostname == "api.deepseek.com" or hostname.endswith(".deepseek.com"))
        ):
            return {"type": "json_object"}
        return response_format

    @staticmethod
    def _message_payload(message: ChatMessage) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.reasoning_content is not None:
            payload["reasoning_content"] = message.reasoning_content
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        return payload


def _load_dotenv(path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries without overwriting the process environment."""
    dotenv_path = path or Path.cwd() / ".env"
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "a").isalnum() or key[0].isdigit():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _project_dotenv_path() -> Path:
    """Return the source-project config used by the editable CLI installation."""
    return Path(__file__).resolve().parents[2] / ".env"
