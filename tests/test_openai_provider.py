import asyncio
import json

import httpx
import pytest

from workchestra.llm.models import ChatMessage, ToolCall, ToolDefinition
from workchestra.llm.openai_compatible import (
    LLMHTTPError,
    LLMTransportError,
    OpenAICompatibleProvider,
)


def test_openai_compatible_payload_and_tool_response() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers["authorization"]
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "test-model",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "reasoning_content": "I should call lookup.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"query":"x"}'},
                    }],
                },
            }],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "prompt_tokens_details": {"cached_tokens": 1},
            },
        })

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="secret",
                model="test-model",
                base_url="https://llm.example/v1/",
                client=client,
            )
            return await provider.tool_call(
                [ChatMessage(role="user", content="find x")],
                tools=[ToolDefinition(
                    name="lookup",
                    description="Look up a value",
                    input_schema={"type": "object"},
                )],
            )

    response = asyncio.run(exercise())

    assert captured["authorization"] == "Bearer secret"
    assert captured["payload"]["tools"][0]["function"]["name"] == "lookup"
    assert response.tool_calls[0].arguments == {"query": "x"}
    assert response.reasoning_content == "I should call lookup."
    assert response.usage["total_tokens"] == 6
    assert response.usage["prompt_tokens_details"] == {"cached_tokens": 1}


def test_reasoning_content_is_sent_back_with_assistant_tool_calls() -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={
            "model": "deepseek-chat",
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "done"},
            }],
        })

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="secret",
                model="deepseek-chat",
                base_url="https://api.deepseek.com/v1",
                client=client,
            )
            await provider.tool_call(
                [ChatMessage(
                    role="assistant",
                    content="I'll look it up.",
                    reasoning_content="I need the lookup tool.",
                    tool_calls=[ToolCall(
                        id="call_1", name="lookup", arguments={"query": "x"}
                    )],
                )],
                tools=[],
            )

    asyncio.run(exercise())
    assert payloads[0]["messages"][0]["reasoning_content"] == (
        "I need the lookup tool."
    )


def test_deepseek_uses_json_object_for_structured_output() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "deepseek-chat",
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '{"tasks": []}'},
            }],
        })

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="secret",
                model="deepseek-chat",
                base_url="https://api.deepseek.com/v1",
                client=client,
            )
            await provider.chat(
                [ChatMessage(role="user", content="Return JSON")],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "plan", "schema": {"type": "object"}},
                },
            )

    asyncio.run(exercise())
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert "JSON Schema exactly" in captured["payload"]["messages"][-1]["content"]
    assert '"type": "object"' in captured["payload"]["messages"][-1]["content"]


def test_from_env_loads_dotenv_without_overwriting_environment(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        'OPENAI_API_KEY="file-secret"\nOPENAI_MODEL=deepseek-chat\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "process-model")

    provider = OpenAICompatibleProvider.from_env()

    assert provider.api_key == "file-secret"
    assert provider.model == "process-model"


def test_deepseek_env_has_compatible_defaults(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=file-secret\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in (
        "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"
    ):
        monkeypatch.delenv(name, raising=False)

    provider = OpenAICompatibleProvider.from_deepseek_env()

    assert provider.api_key == "file-secret"
    assert provider.model == "deepseek-chat"
    assert provider.base_url == "https://api.deepseek.com/v1"


def test_deepseek_env_falls_back_to_installation_project(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import workchestra.llm.openai_compatible as provider_module

    fallback = tmp_path / "installation.env"
    fallback.write_text("DEEPSEEK_API_KEY=installation-secret\n", encoding="utf-8")
    working_directory = tmp_path / "other-project"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(provider_module, "_project_dotenv_path", lambda: fallback)

    provider = OpenAICompatibleProvider.from_deepseek_env()

    assert provider.api_key == "installation-secret"


def test_http_error_exposes_provider_detail_without_request_secret() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={
            "error": {"message": "Missing reasoning_content", "type": "bad_request"}
        })

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="never-expose-this",
                model="deepseek-chat",
                client=client,
            )
            await provider.chat([ChatMessage(role="user", content="hello")])

    with pytest.raises(LLMHTTPError, match="Missing reasoning_content") as caught:
        asyncio.run(exercise())
    assert "never-expose-this" not in str(caught.value)


def test_transient_transport_error_is_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("temporary", request=request)
        return httpx.Response(200, json={
            "model": "test-model",
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "recovered"},
            }],
        })

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="secret",
                model="test-model",
                client=client,
                retry_backoff=0,
            )
            return await provider.chat([ChatMessage(role="user", content="hello")])

    assert asyncio.run(exercise()).content == "recovered"
    assert attempts == 2


def test_transport_error_is_sanitized_after_retry_exhaustion() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret-bearing low-level detail", request=request)

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(
                api_key="never-expose-this",
                model="test-model",
                client=client,
                max_transport_retries=1,
                retry_backoff=0,
            )
            await provider.chat([ChatMessage(role="user", content="hello")])

    with pytest.raises(LLMTransportError, match="after 2 attempts") as caught:
        asyncio.run(exercise())
    assert "never-expose-this" not in str(caught.value)
    assert "secret-bearing" not in str(caught.value)
