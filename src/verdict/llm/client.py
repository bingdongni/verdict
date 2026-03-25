"""Unified LLM client wrapping *litellm* for provider-agnostic completions.

Handles retries, token accounting, and structured output parsing so that
agent implementations never interact with HTTP directly.
"""

from __future__ import annotations

import json
import time
from typing import Any

import litellm
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from verdict.config import VerdictSettings, get_settings
from verdict.exceptions import (
    LLMConnectionError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponseError,
    LLMTokenBudgetError,
)
from verdict.logging import get_logger
from verdict.types import JsonDict, ModelName, Role, TokenCount

log = get_logger(__name__)

litellm.drop_params = True
litellm.set_verbose = False


class ChatMessage(BaseModel):
    """A single message in a chat history."""

    role: Role
    content: str


class LLMResponse(BaseModel):
    """Parsed response from an LLM completion call.

    Attributes:
        content: The text body of the assistant reply.
        model: Actual model string returned by the provider.
        prompt_tokens: Tokens consumed by the prompt.
        completion_tokens: Tokens in the generated completion.
        latency_ms: Wall-clock milliseconds for the round-trip.
        raw: Full provider response dict (for debugging).
    """

    content: str
    model: str = ""
    prompt_tokens: TokenCount = 0
    completion_tokens: TokenCount = 0
    latency_ms: float = 0.0
    raw: JsonDict | None = None

    @property
    def total_tokens(self) -> TokenCount:
        return self.prompt_tokens + self.completion_tokens


class TokenTracker:
    """Running total of token consumption within a session."""

    def __init__(self, budget: int) -> None:
        self._budget = budget
        self._used = 0

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self._budget - self._used)

    def consume(self, tokens: int) -> None:
        self._used += tokens
        if self._used > self._budget:
            raise LLMTokenBudgetError(
                "Session token budget exhausted",
                used=self._used,
                budget=self._budget,
            )

    def reset(self) -> None:
        self._used = 0


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (LLMConnectionError, LLMRateLimitError))


class LLMClient:
    """High-level interface for making LLM completion calls.

    Instantiate once per ``Tribunal`` session.  The client manages
    retries, token tracking, and fallback models internally.

    Args:
        settings: Override global settings (useful for tests).
        token_tracker: Shared tracker for session-wide token accounting.
    """

    def __init__(
        self,
        settings: VerdictSettings | None = None,
        token_tracker: TokenTracker | None = None,
    ) -> None:
        self._cfg = (settings or get_settings()).llm
        self.tracker = token_tracker or TokenTracker(self._cfg.token_budget_per_session)

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: ModelName | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and return the parsed response.

        Args:
            messages: Conversation history to send.
            model: Override the default model for this call.
            temperature: Override default temperature.
            max_tokens: Override default max_tokens.
            response_format: Optional JSON-mode schema hint.

        Returns:
            Parsed ``LLMResponse`` with content, token counts, and latency.

        Raises:
            LLMConnectionError: Network-level failure.
            LLMRateLimitError: Provider returned 429.
            LLMRefusalError: Model refused on policy grounds.
            LLMResponseError: Unparseable response body.
            LLMTokenBudgetError: Session budget exceeded.
        """
        effective_model = model or self._cfg.default_model
        msgs = [{"role": m.role.value, "content": m.content} for m in messages]

        kwargs: dict[str, Any] = {
            "model": effective_model,
            "messages": msgs,
            "temperature": temperature if temperature is not None else self._cfg.temperature,
            "max_tokens": max_tokens or self._cfg.max_tokens,
            "timeout": self._cfg.timeout_seconds,
        }
        if response_format:
            kwargs["response_format"] = response_format
        if self._cfg.api_base:
            kwargs["api_base"] = self._cfg.api_base

        return await self._call_with_retry(kwargs, effective_model)

    async def complete_text(
        self,
        prompt: str,
        *,
        system: str = "",
        model: ModelName | None = None,
        temperature: float | None = None,
    ) -> str:
        """Convenience wrapper that returns only the text content."""
        messages = []
        if system:
            messages.append(ChatMessage(role=Role.SYSTEM, content=system))
        messages.append(ChatMessage(role=Role.USER, content=prompt))
        resp = await self.complete(messages, model=model, temperature=temperature)
        return resp.content

    async def complete_json(
        self,
        prompt: str,
        *,
        system: str = "",
        model: ModelName | None = None,
    ) -> JsonDict:
        """Request a JSON response and parse it.

        Falls back to extracting the first JSON block from the response
        if the provider does not honour ``response_format``.
        """
        messages = []
        sys_text = (system + "\n\n" if system else "") + (
            "Respond with valid JSON only. No markdown fences, no commentary."
        )
        messages.append(ChatMessage(role=Role.SYSTEM, content=sys_text))
        messages.append(ChatMessage(role=Role.USER, content=prompt))

        resp = await self.complete(
            messages,
            model=model,
            response_format={"type": "json_object"},
        )
        return self._parse_json(resp.content)

    async def _call_with_retry(
        self, kwargs: dict[str, Any], model: str
    ) -> LLMResponse:
        last_error: Exception | None = None
        for attempt in range(1, self._cfg.max_retries + 2):
            t0 = time.perf_counter()
            try:
                raw = await litellm.acompletion(**kwargs)
                latency = (time.perf_counter() - t0) * 1000

                content = raw.choices[0].message.content or ""
                usage = raw.usage or {}
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0

                self.tracker.consume(prompt_tokens + completion_tokens)

                log.debug(
                    "llm_response",
                    model=model,
                    attempt=attempt,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=round(latency, 1),
                )

                return LLMResponse(
                    content=content,
                    model=getattr(raw, "model", model),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency,
                )

            except litellm.RateLimitError as exc:
                last_error = LLMRateLimitError(str(exc), model=model, attempt=attempt)
                log.warning("rate_limited", model=model, attempt=attempt)
            except litellm.AuthenticationError as exc:
                raise LLMConnectionError(str(exc), model=model) from exc
            except litellm.ContentPolicyViolationError as exc:
                raise LLMRefusalError(str(exc), model=model) from exc
            except (litellm.APIConnectionError, litellm.Timeout) as exc:
                last_error = LLMConnectionError(str(exc), model=model, attempt=attempt)
                log.warning("connection_error", model=model, attempt=attempt)
            except Exception as exc:
                raise LLMResponseError(str(exc), model=model) from exc

            if attempt <= self._cfg.max_retries:
                delay = self._cfg.retry_base_delay * (2 ** (attempt - 1))
                log.info("retrying", delay=delay, attempt=attempt)
                import asyncio
                await asyncio.sleep(delay)

        if model != self._cfg.fallback_model and self._cfg.fallback_model:
            log.warning("falling_back", from_model=model, to=self._cfg.fallback_model)
            kwargs["model"] = self._cfg.fallback_model
            return await self._call_with_retry(kwargs, self._cfg.fallback_model)

        raise last_error or LLMConnectionError("All retries exhausted", model=model)

    @staticmethod
    def _parse_json(text: str) -> JsonDict:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [ln for ln in lines if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
        try:
            return json.loads(cleaned)  # type: ignore[no-any-return]
        except json.JSONDecodeError as exc:
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(cleaned[start:end])  # type: ignore[no-any-return]
                except json.JSONDecodeError:
                    pass
            raise LLMResponseError(
                "Failed to parse JSON from LLM response",
                raw_text=cleaned[:500],
            ) from exc
