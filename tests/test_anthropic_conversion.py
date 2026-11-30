"""Anthropic provider translation to and from the OpenAI wire format."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.models.schemas import ChatCompletionRequest, ChatMessage, MessageRole
from src.providers.anthropic import AnthropicProvider, _convert_messages
from src.providers.base import ProviderRequestError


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
    [('{"city": "Paris"}', {"city": "Paris"}), ({"city": "Paris"}, {"city": "Paris"}), ("", {}), (None, {})],
)
def test_tool_call_arguments_become_an_object(arguments, expected):
    _, messages = _convert_messages(_tool_request(arguments))
    assert messages[1]["content"][0]["input"] == expected


@pytest.mark.parametrize("arguments", ["not json", '{"city": ', "[1, 2]", '"Paris"'])
def test_malformed_tool_call_arguments_fail_loudly(arguments):
    # Silently sending {} would make the model see a call it never made.
    with pytest.raises(ProviderRequestError, match="get_weather"):
        _convert_messages(_tool_request(arguments))


def _stream_events(stop_reason):
    def event(type_, **attrs):
        e = MagicMock()
        e.type = type_
        for name, value in attrs.items():
            setattr(e, name, value)
        return e

    events = [event("content_block_delta", delta=MagicMock(text="hi"))]
    if stop_reason is not None:
        events.append(event("message_delta", delta=MagicMock(stop_reason=stop_reason)))
    events.append(event("message_stop"))
    return events


@pytest.mark.parametrize(
    "stop_reason,expected",
    [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("surprise", "stop"),
        (None, "stop"),
    ],
)
async def test_stream_final_chunk_reports_the_real_finish_reason(stop_reason, expected):
    events = _stream_events(stop_reason)

    async def aiter_events():
        for e in events:
            yield e

    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=False)
    stream.__aiter__ = lambda self: aiter_events()
    with patch("src.providers.anthropic.anthropic.AsyncAnthropic"):
        provider = AnthropicProvider(api_key="k")
    provider._client = MagicMock(messages=MagicMock(stream=MagicMock(return_value=stream)))

    request = ChatCompletionRequest(
        model="claude-haiku-4-5", messages=[ChatMessage(role=MessageRole.user, content="x")]
    )
    chunks = [c async for c in provider.stream(request)]
    assert chunks[-1].choices[0].finish_reason == expected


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
