"""Anthropic provider translation to and from the OpenAI wire format."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.models.schemas import ChatCompletionRequest, ChatMessage, MessageRole
from src.providers.anthropic import AnthropicProvider, _convert_messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason,expected",
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        (None, "stop"),
    ],
)
async def test_finish_reason_is_openai_compatible(stop_reason, expected):
    with patch("src.providers.anthropic.anthropic.AsyncAnthropic"):
        provider = AnthropicProvider(api_key="k")
    resp = MagicMock(id="msg_1", model="claude-haiku-4-5", stop_reason=stop_reason)
    resp.content = [MagicMock(text="hi")]
    resp.usage = MagicMock(input_tokens=1, output_tokens=1)
    provider._client = MagicMock(messages=MagicMock(create=AsyncMock(return_value=resp)))
    out = await provider.complete(
        ChatCompletionRequest(
            model="claude-haiku-4-5",
            messages=[ChatMessage(role=MessageRole.user, content="x")],
        )
    )
    assert out.choices[0].finish_reason == expected


def _tool_request(arguments):
    return ChatCompletionRequest(
        model="claude-haiku-4-5",
        messages=[
            ChatMessage(role=MessageRole.user, content="weather?"),
            ChatMessage(
                role=MessageRole.assistant,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments},
                    }
                ],
            ),
        ],
    )


@pytest.mark.parametrize(
    "arguments,expected",
    [('{"city": "Paris"}', {"city": "Paris"}), ({"city": "Paris"}, {"city": "Paris"}), ("", {}), ("not json", {})],
)
def test_tool_call_arguments_become_an_object(arguments, expected):
    _, messages = _convert_messages(_tool_request(arguments))
    assert messages[1]["content"][0]["input"] == expected


def test_every_system_message_is_kept():
    req = ChatCompletionRequest(
        model="claude-haiku-4-5",
        messages=[
            ChatMessage(role=MessageRole.system, content="RULE-ONE"),
            ChatMessage(role=MessageRole.system, content="RULE-TWO"),
            ChatMessage(role=MessageRole.user, content="hi"),
        ],
    )
    system, _ = _convert_messages(req)
    assert "RULE-ONE" in system and "RULE-TWO" in system


def test_no_system_message_gives_none():
    req = ChatCompletionRequest(
        model="claude-haiku-4-5",
        messages=[ChatMessage(role=MessageRole.user, content="hi")],
    )
    assert _convert_messages(req)[0] is None
