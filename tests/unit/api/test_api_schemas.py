import pytest
from pydantic import ValidationError

from mini_infer.api.schemas import (
    MAX_STOP_CHARS,
    MAX_STOP_SEQUENCES,
    ChatCompletionRequest,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionUsage,
    ResponseFormat,
)


def test_completion_request_defaults() -> None:
    req = CompletionRequest(model="m", prompt="p")
    assert req.max_tokens == 16
    assert req.temperature == 0.0
    assert req.top_p == 1.0
    assert req.top_k == 0
    assert req.stream is False


def test_completion_request_requires_model_and_prompt() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest(prompt="p")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        CompletionRequest(model="m")  # type: ignore[call-arg]


def test_completion_request_accepts_stream_flag() -> None:
    req = CompletionRequest(model="m", prompt="p", stream=True)
    assert req.stream is True


def test_completion_request_rejects_empty_prompt() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="")


def test_completion_request_rejects_oversized_prompt() -> None:
    """Prompt length is bounded by `MINI_INFER_MAX_PROMPT_CHARS` (default 131072)."""
    from mini_infer.api.schemas import MAX_PROMPT_CHARS

    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="x" * (MAX_PROMPT_CHARS + 1))


def test_completion_request_rejects_invalid_max_tokens() -> None:
    """`max_tokens` must be in [1, MAX_OUTPUT_TOKENS]."""
    from mini_infer.api.schemas import MAX_OUTPUT_TOKENS

    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", max_tokens=0)
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", max_tokens=-1)
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", max_tokens=MAX_OUTPUT_TOKENS + 1)


def test_completion_request_rejects_invalid_sampling_params() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", temperature=-0.1)
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", top_p=0.0)
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", top_p=1.1)
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", top_k=-1)


def test_completion_response_round_trips_through_json() -> None:
    resp = CompletionResponse(
        id="cmpl-abc",
        created=1234,
        model="m",
        choices=[CompletionChoice(text="hello", finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )
    blob = resp.model_dump_json()
    parsed = CompletionResponse.model_validate_json(blob)
    assert parsed == resp
    assert parsed.object == "text_completion"


def test_stop_sequences_accept_str_and_list_and_reject_invalid() -> None:
    assert CompletionRequest(model="m", prompt="p", stop="END").stop_sequences == ("END",)
    assert CompletionRequest(model="m", prompt="p", stop=["a", "b"]).stop_sequences == ("a", "b")
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", stop="")
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", stop=["ok", ""])
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", stop=["x"] * (MAX_STOP_SEQUENCES + 1))
    with pytest.raises(ValidationError):
        CompletionRequest(model="m", prompt="p", stop="x" * (MAX_STOP_CHARS + 1))


def test_response_format_validation() -> None:
    assert ResponseFormat(type="text").type == "text"
    assert ResponseFormat(type="json_object").type == "json_object"
    schema_fmt = ResponseFormat.model_validate(
        {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
    )
    assert schema_fmt.json_schema is not None
    assert schema_fmt.json_schema.schema_ == {"type": "object"}
    assert ResponseFormat(type="regex", regex="[0-9]+").regex == "[0-9]+"

    with pytest.raises(ValidationError):
        ResponseFormat(type="json_schema")
    with pytest.raises(ValidationError):
        ResponseFormat(type="regex")
    with pytest.raises(ValidationError):
        ResponseFormat(type="text", regex="abc")


def test_chat_completion_request_validation() -> None:
    from mini_infer.api.schemas import MAX_PROMPT_CHARS

    req = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=16,
        max_completion_tokens=8,
        stop="END",
    )
    assert req.effective_max_tokens == 8
    assert req.stop_sequences == ("END",)

    with pytest.raises(ValidationError):
        ChatCompletionRequest(model="m", messages=[])
    half = MAX_PROMPT_CHARS // 2 + 1
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="m",
            messages=[
                ChatMessage(role="user", content="a" * half),
                ChatMessage(role="assistant", content="b" * half),
            ],
        )
