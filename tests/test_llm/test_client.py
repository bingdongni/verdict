"""Tests for verdict.llm.client."""

from __future__ import annotations

import pytest

from verdict.exceptions import LLMResponseError, LLMTokenBudgetError
from verdict.llm.client import ChatMessage, LLMClient, LLMResponse, TokenTracker
from verdict.types import Role


class TestTokenTracker:
    def test_initial_state(self) -> None:
        tracker = TokenTracker(budget=1000)
        assert tracker.used == 0
        assert tracker.remaining == 1000

    def test_consume(self) -> None:
        tracker = TokenTracker(budget=1000)
        tracker.consume(300)
        assert tracker.used == 300
        assert tracker.remaining == 700

    def test_consume_over_budget(self) -> None:
        tracker = TokenTracker(budget=100)
        with pytest.raises(LLMTokenBudgetError):
            tracker.consume(200)

    def test_consume_exact_budget(self) -> None:
        tracker = TokenTracker(budget=100)
        tracker.consume(100)
        assert tracker.remaining == 0

    def test_reset(self) -> None:
        tracker = TokenTracker(budget=1000)
        tracker.consume(500)
        tracker.reset()
        assert tracker.used == 0
        assert tracker.remaining == 1000

    def test_multiple_consumes(self) -> None:
        tracker = TokenTracker(budget=1000)
        tracker.consume(200)
        tracker.consume(300)
        assert tracker.used == 500
        assert tracker.remaining == 500


class TestChatMessage:
    def test_creation(self) -> None:
        msg = ChatMessage(role=Role.USER, content="Hello")
        assert msg.role == Role.USER
        assert msg.content == "Hello"

    def test_system_message(self) -> None:
        msg = ChatMessage(role=Role.SYSTEM, content="You are helpful.")
        assert msg.role == Role.SYSTEM


class TestLLMResponse:
    def test_total_tokens(self) -> None:
        resp = LLMResponse(content="ok", prompt_tokens=100, completion_tokens=50)
        assert resp.total_tokens == 150

    def test_zero_tokens(self) -> None:
        resp = LLMResponse(content="ok")
        assert resp.total_tokens == 0


class TestLLMClientParseJson:
    def test_clean_json(self) -> None:
        result = LLMClient._parse_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_with_fences(self) -> None:
        text = '```json\n{"key": "value"}\n```'
        result = LLMClient._parse_json(text)
        assert result == {"key": "value"}

    def test_json_with_preamble(self) -> None:
        text = 'Here is the result:\n{"key": "value"}\nDone.'
        result = LLMClient._parse_json(text)
        assert result == {"key": "value"}

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(LLMResponseError):
            LLMClient._parse_json("not json at all")

    def test_nested_json(self) -> None:
        text = '{"a": {"b": [1, 2, 3]}, "c": true}'
        result = LLMClient._parse_json(text)
        assert result["a"]["b"] == [1, 2, 3]
        assert result["c"] is True

    def test_json_with_whitespace(self) -> None:
        text = '  \n  {"key": "value"}  \n  '
        result = LLMClient._parse_json(text)
        assert result == {"key": "value"}
