"""LLM client. The only module that knows about google-genai.

The runtime talks to `LLMClient` with canonical `Message`s, so swapping providers
later means adding another class here, not touching the runtime or plugins.
"""

from __future__ import annotations

import base64
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from google import genai
from google.genai import errors, types

from core.models import Message, ToolCall
from core.tools import ToolSpec

THOUGHT_SIGNATURE = "thought_signature"
PROVIDER_CALL_ID = "call_id"


class LLMError(RuntimeError):
    """The provider failed after retries, or returned something unusable."""


@dataclass(frozen=True)
class LLMReply:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    finish_reason: str | None = None


class LLMClient(Protocol):
    async def generate(
        self, *, model: str, system_prompt: str, history: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply: ...


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        attempts: int = 3,
        initial_retry_delay_seconds: float = 2.0,
        timeout_seconds: float = 60.0,
    ) -> None:
        # The SDK retries 429, 5xx, timeouts and transient network errors with exponential backoff.
        # Without a timeout a stalled request would hold the channel lock forever.
        retry = types.HttpRetryOptions(attempts=attempts, initial_delay=initial_retry_delay_seconds)
        http_options = types.HttpOptions(timeout=int(timeout_seconds * 1000), retry_options=retry)
        self._client = genai.Client(api_key=api_key, http_options=http_options)

    async def generate(
        self, *, model: str, system_prompt: str, history: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=[_declaration(spec) for spec in tools])] if tools else None,
            # The runtime runs tools itself so it can gate side effects behind approval.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        started = time.perf_counter()
        try:
            response = await self._client.aio.models.generate_content(
                model=model, contents=to_contents(history), config=config
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini error {exc.code}: {exc.message}") from exc
        except Exception as exc:
            # Network failures surface as transport-specific exception types once retries run out.
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        return parse_response(response, latency_ms=(time.perf_counter() - started) * 1000)


def _declaration(spec: ToolSpec) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=spec.name, description=spec.description, parameters_json_schema=spec.parameters
    )


def to_contents(history: Sequence[Message]) -> list[types.Content]:
    """Map canonical history to Gemini contents, merging consecutive parts with the same role."""
    provider_call_ids = {
        m.tool_call.provider_data[PROVIDER_CALL_ID]
        for m in history
        if m.tool_call is not None and PROVIDER_CALL_ID in m.tool_call.provider_data
    }
    contents: list[types.Content] = []
    for message in history:
        role, part = _to_part(message, provider_call_ids)
        if contents and contents[-1].role == role and contents[-1].parts is not None:
            contents[-1].parts.append(part)
        else:
            contents.append(types.Content(role=role, parts=[part]))
    return contents


def _to_part(message: Message, provider_call_ids: set[str]) -> tuple[str, types.Part]:
    if message.tool_call is not None:
        call = message.tool_call
        signature = call.provider_data.get(THOUGHT_SIGNATURE)
        return "model", types.Part(
            function_call=types.FunctionCall(
                id=call.provider_data.get(PROVIDER_CALL_ID), name=call.name, args=call.args
            ),
            thought_signature=base64.b64decode(signature) if signature else None,
        )
    if message.tool_result is not None:
        result = message.tool_result
        response_id = result.call_id if result.call_id in provider_call_ids else None
        return "user", types.Part(
            function_response=types.FunctionResponse(id=response_id, name=result.name, response=result.output)
        )
    role = "model" if message.role == "assistant" else "user"
    return role, types.Part.from_text(text=message.text or "")


def parse_response(response: types.GenerateContentResponse, latency_ms: float) -> LLMReply:
    candidates = response.candidates or []
    if not candidates:
        feedback = response.prompt_feedback
        reason = feedback.block_reason if feedback else None
        raise LLMError(f"Gemini returned no candidates (block reason: {reason})")

    candidate = candidates[0]
    parts = candidate.content.parts if candidate.content and candidate.content.parts else []
    texts: list[str] = []
    calls: list[ToolCall] = []
    for part in parts:
        if part.thought:
            continue
        if part.function_call is not None and part.function_call.name:
            calls.append(_to_tool_call(part))
        elif part.text:
            texts.append(part.text)

    usage = response.usage_metadata
    return LLMReply(
        text="".join(texts) or None,
        tool_calls=calls,
        input_tokens=usage.prompt_token_count if usage else None,
        output_tokens=usage.candidates_token_count if usage else None,
        latency_ms=latency_ms,
        finish_reason=str(candidate.finish_reason) if candidate.finish_reason else None,
    )


def _to_tool_call(part: types.Part) -> ToolCall:
    call = part.function_call
    assert call is not None and call.name is not None
    # Gemini requires the thought signature to be sent back with the call on later requests.
    provider_data = (
        {THOUGHT_SIGNATURE: base64.b64encode(part.thought_signature).decode()} if part.thought_signature else {}
    )
    if call.id:
        provider_data[PROVIDER_CALL_ID] = call.id
    return ToolCall(
        id=call.id or uuid.uuid4().hex, name=call.name, args=dict(call.args or {}), provider_data=provider_data
    )
