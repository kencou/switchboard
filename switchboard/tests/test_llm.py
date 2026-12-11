from __future__ import annotations

import base64

from google.genai import types

from core.llm import PROVIDER_CALL_ID, THOUGHT_SIGNATURE, parse_response, to_contents
from core.models import Message, ToolCall, ToolResult


def model_response(*parts: types.Part) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))]
    )


def test_parallel_calls_and_results_merge_into_one_content_each() -> None:
    history = [
        Message("user", text="hi"),
        Message("tool_call", tool_call=ToolCall("a", "t1", {})),
        Message("tool_call", tool_call=ToolCall("b", "t2", {})),
        Message("tool_result", tool_result=ToolResult("a", "t1", {"result": 1})),
        Message("tool_result", tool_result=ToolResult("b", "t2", {"result": 2})),
    ]

    contents = to_contents(history)

    assert [(c.role, len(c.parts or [])) for c in contents] == [("user", 1), ("model", 2), ("user", 2)]


def test_thought_signature_survives_round_trip() -> None:
    signature = b"\x01\x02sig"
    response = model_response(
        types.Part(function_call=types.FunctionCall(name="t", args={"x": 1}), thought_signature=signature)
    )

    reply = parse_response(response, latency_ms=0)
    call = reply.tool_calls[0]
    assert call.provider_data[THOUGHT_SIGNATURE] == base64.b64encode(signature).decode()

    (content,) = to_contents([Message("tool_call", tool_call=call)])
    assert content.parts is not None and content.parts[0].thought_signature == signature


def test_provider_call_id_is_echoed_and_generated_id_is_not() -> None:
    response = model_response(
        types.Part(function_call=types.FunctionCall(id="gemini-1", name="t1", args={})),
        types.Part(function_call=types.FunctionCall(name="t2", args={})),
    )
    with_id, without_id = parse_response(response, latency_ms=0).tool_calls
    assert with_id.id == "gemini-1" and with_id.provider_data[PROVIDER_CALL_ID] == "gemini-1"

    history = [
        Message("tool_call", tool_call=with_id),
        Message("tool_call", tool_call=without_id),
        Message("tool_result", tool_result=ToolResult(with_id.id, "t1", {})),
        Message("tool_result", tool_result=ToolResult(without_id.id, "t2", {})),
    ]
    calls, results = to_contents(history)

    assert calls.parts is not None and results.parts is not None
    assert [p.function_call.id for p in calls.parts if p.function_call] == ["gemini-1", None]
    assert [p.function_response.id for p in results.parts if p.function_response] == ["gemini-1", None]
