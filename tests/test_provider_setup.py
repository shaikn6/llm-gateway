"""Ollama usage reporting and Anthropic-less gateway routing."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.gateway.router import GatewayRouter
from src.models.schemas import ChatCompletionRequest, ChatMessage, MessageRole
from src.providers.base import ProviderAuthError
from src.providers.ollama import OllamaProvider


def _ollama_request():
    return ChatCompletionRequest(
        model="llama3", messages=[ChatMessage(role=MessageRole.user, content="x")]
    )


async def _complete(payload):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = payload
    client = AsyncMock()
    client.post = AsyncMock(return_value=resp)
    with patch("src.providers.ollama.httpx.AsyncClient", return_value=client):
        provider = OllamaProvider()
    return await provider.complete(_ollama_request())


@pytest.mark.asyncio
async def test_ollama_reports_token_usage():
    out = await _complete(
        {"message": {"content": "ok"}, "prompt_eval_count": 12, "eval_count": 7, "done": True}
    )
    assert (out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens) == (
        12,
        7,
        19,
    )


@pytest.mark.asyncio
async def test_ollama_usage_defaults_to_zero_when_absent():
    out = await _complete({"message": {"content": "ok"}, "done": True})
    assert out.usage.total_tokens == 0


def test_router_serves_other_providers_without_an_anthropic_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    router = GatewayRouter(anthropic_key="", openai_key="sk-openai")
    assert router.route("gpt-4o").name == "openai"
    assert router.route("ollama/llama3").name == "ollama"
    with pytest.raises(ProviderAuthError):
        router.route("claude-haiku-4-5")
