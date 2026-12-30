"""OpenAI tool-call extraction for non-streaming and streaming chat responses.

See ADR-070. Supports Hermes and Qwen `<tool_call>...</tool_call>` blocks,
Mistral `[TOOL_CALLS]` JSON arrays, and raw JSON calls matching a declared tool
name. Malformed tool blocks fall back to plain text so no output is dropped.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Collection
from typing import Any, Literal
from uuid import uuid4

from mini_infer.api.schemas import (
    ToolCall,
    ToolCallDelta,
    ToolCallDeltaFunction,
    ToolCallFunction,
)

ToolParserMode = Literal["auto", "hermes", "mistral", "json"]
_VALID_MODES: frozenset[str] = frozenset({"auto", "hermes", "mistral", "json"})

_HERMES_OPEN = "<tool_call>"
_HERMES_CLOSE = "</tool_call>"
_MISTRAL_OPEN = "[TOOL_CALLS]"


def tool_parser_from_env() -> ToolParserMode:
    """Read `MINI_INFER_TOOL_CALL_PARSER` from the environment."""
    raw = os.environ.get("MINI_INFER_TOOL_CALL_PARSER", "auto").strip().lower()
    if raw not in _VALID_MODES:
        raise ValueError(
            f"MINI_INFER_TOOL_CALL_PARSER must be one of {sorted(_VALID_MODES)}, got {raw!r}"
        )
    if raw == "hermes":
        return "hermes"
    if raw == "mistral":
        return "mistral"
    if raw == "json":
        return "json"
    return "auto"


@dataclasses.dataclass(frozen=True)
class ParsedToolCalls:
    """Extracted prose content and structured tool calls from one completion."""

    content: str | None
    tool_calls: list[ToolCall]


def _make_call_id() -> str:
    return f"call_{uuid4().hex[:24]}"


def _normalize_call_obj(obj: Any, allowed_names: Collection[str]) -> ToolCall | None:
    """Convert a decoded JSON dict into a `ToolCall`, or return None if invalid."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    if allowed_names and name not in allowed_names:
        return None
    if "arguments" in obj:
        raw_args = obj["arguments"]
    elif "parameters" in obj:
        raw_args = obj["parameters"]
    else:
        return None
    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
    return ToolCall(
        id=_make_call_id(),
        function=ToolCallFunction(name=name, arguments=args_str),
    )


def _strip_code_fence(text: str) -> str:
    """Strip one outer Markdown code fence (` ``` ` or ` ```json `) in linear time."""
    if text.startswith("```") and text.endswith("```") and len(text) >= 6:
        inner = text[3:-3]
        if inner.startswith("json"):
            inner = inner[4:]
        return inner.strip()
    return text


def _decode_json_calls(raw: str, allowed_names: Collection[str]) -> list[ToolCall]:
    """Decode one JSON object or list of objects into `ToolCall` items."""
    text = _strip_code_fence(raw.strip())
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return []
    items = decoded if isinstance(decoded, list) else [decoded]
    calls: list[ToolCall] = []
    for item in items:
        call = _normalize_call_obj(item, allowed_names)
        if call is None:
            return []
        calls.append(call)
    return calls


def _parse_hermes(text: str, allowed_names: Collection[str]) -> ParsedToolCalls | None:
    """Extract `<tool_call>...</tool_call>` blocks in linear time."""
    calls: list[ToolCall] = []
    kept_parts: list[str] = []
    cursor = 0
    while True:
        open_idx = text.find(_HERMES_OPEN, cursor)
        if open_idx == -1:
            break
        close_idx = text.find(_HERMES_CLOSE, open_idx + len(_HERMES_OPEN))
        if close_idx == -1:
            break
        kept_parts.append(text[cursor:open_idx])
        inner = text[open_idx + len(_HERMES_OPEN) : close_idx]
        block_calls = _decode_json_calls(inner, allowed_names)
        if block_calls:
            calls.extend(block_calls)
        else:
            # Keep malformed blocks in content so no model output is lost.
            kept_parts.append(text[open_idx : close_idx + len(_HERMES_CLOSE)])
        cursor = close_idx + len(_HERMES_CLOSE)
    if not calls:
        return None
    kept_parts.append(text[cursor:])
    prose = "".join(kept_parts).strip()
    return ParsedToolCalls(content=prose or None, tool_calls=calls)


def _parse_mistral(text: str, allowed_names: Collection[str]) -> ParsedToolCalls | None:
    idx = text.find(_MISTRAL_OPEN)
    if idx == -1:
        return None
    payload = text[idx + len(_MISTRAL_OPEN) :]
    calls = _decode_json_calls(payload, allowed_names)
    if not calls:
        return None
    prose = text[:idx].strip()
    return ParsedToolCalls(content=prose or None, tool_calls=calls)


def _parse_raw_json(text: str, allowed_names: Collection[str]) -> ParsedToolCalls | None:
    stripped = text.strip()
    if not stripped or stripped[0] not in {"{", "[", "`"}:
        return None
    calls = _decode_json_calls(stripped, allowed_names)
    if not calls:
        return None
    return ParsedToolCalls(content=None, tool_calls=calls)


def parse_tool_calls(
    text: str,
    *,
    allowed_names: Collection[str],
    parser: ToolParserMode = "auto",
) -> ParsedToolCalls:
    """Extract tool calls from a completed assistant reply."""
    if parser in {"auto", "hermes"}:
        parsed = _parse_hermes(text, allowed_names)
        if parsed is not None:
            return parsed
    if parser in {"auto", "mistral"}:
        parsed = _parse_mistral(text, allowed_names)
        if parsed is not None:
            return parsed
    if parser in {"auto", "json"}:
        parsed = _parse_raw_json(text, allowed_names)
        if parsed is not None:
            return parsed
    return ParsedToolCalls(content=text, tool_calls=[])


def _longest_tag_prefix(text: str, tags: tuple[str, ...]) -> int:
    """Return the longest suffix length of `text` that starts any tag in `tags`."""
    best = 0
    for tag in tags:
        upper = min(len(text), len(tag) - 1)
        for length in range(upper, best, -1):
            if text.endswith(tag[:length]):
                best = length
                break
    return best


class StreamingToolCallParser:
    """Incremental parser that emits prose deltas and completed `ToolCallDelta` items.

    Normal prose streams as soon as tokens arrive, holding only a short tail
    that can start `<tool_call>` or `[TOOL_CALLS]`. Whitespace before the first
    tool call or between parallel tool calls is held so it is dropped when a
    tool call follows and preserved if prose follows.
    """

    def __init__(
        self,
        *,
        allowed_names: Collection[str],
        parser: ToolParserMode = "auto",
    ) -> None:
        self._allowed_names = set(allowed_names)
        self._parser = parser
        self._use_hermes = parser in {"auto", "hermes"}
        self._use_mistral = parser in {"auto", "mistral"}
        self._use_json = parser in {"auto", "json"}
        tags: list[str] = []
        if self._use_hermes:
            tags.append(_HERMES_OPEN)
        if self._use_mistral:
            tags.append(_MISTRAL_OPEN)
        self._open_tags = tuple(tags)

        self._buffer = ""
        self._pending_ws = ""
        self._emitted_prose = False
        self._mode: Literal["start", "prose", "hermes", "mistral", "json"] = (
            "start" if self._use_json else "prose"
        )
        self._next_index = 0

    @property
    def has_tool_calls(self) -> bool:
        return self._next_index > 0

    def _to_deltas(self, calls: list[ToolCall]) -> list[ToolCallDelta]:
        deltas: list[ToolCallDelta] = []
        for call in calls:
            deltas.append(
                ToolCallDelta(
                    index=self._next_index,
                    id=call.id,
                    type="function",
                    function=ToolCallDeltaFunction(
                        name=call.function.name,
                        arguments=call.function.arguments,
                    ),
                )
            )
            self._next_index += 1
        return deltas

    def _emit_prose(self, chunk: str, content_parts: list[str]) -> None:
        """Emit prose, holding whitespace-only chunks before or after tool calls."""
        if not chunk:
            return
        if not chunk.strip() and (self._next_index > 0 or not self._emitted_prose):
            self._pending_ws += chunk
            return
        if self._pending_ws:
            content_parts.append(self._pending_ws)
            self._pending_ws = ""
        content_parts.append(chunk)
        self._emitted_prose = True

    def push(self, text: str) -> tuple[str, list[ToolCallDelta]]:
        """Feed one streamed text chunk and return `(content_delta, tool_deltas)`."""
        if not text:
            return "", []
        self._buffer += text
        content_parts: list[str] = []
        tool_deltas: list[ToolCallDelta] = []

        while True:
            if self._mode == "start":
                stripped = self._buffer.lstrip()
                if not stripped:
                    break
                if stripped[0] in {"{", "[", "`"}:
                    if self._use_mistral and stripped.startswith(_MISTRAL_OPEN):
                        self._mode = "mistral"
                        break
                    self._mode = "json"
                    break
                self._mode = "prose"

            if self._mode == "prose":
                earliest_idx: int | None = None
                earliest_tag: str | None = None
                for tag in self._open_tags:
                    idx = self._buffer.find(tag)
                    if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                        earliest_idx = idx
                        earliest_tag = tag
                if earliest_idx is not None and earliest_tag is not None:
                    self._emit_prose(self._buffer[:earliest_idx], content_parts)
                    self._buffer = self._buffer[earliest_idx:]
                    self._mode = "hermes" if earliest_tag == _HERMES_OPEN else "mistral"
                    continue
                hold = _longest_tag_prefix(self._buffer, self._open_tags)
                if hold == 0:
                    if self._buffer:
                        self._emit_prose(self._buffer, content_parts)
                        self._buffer = ""
                elif len(self._buffer) > hold:
                    cut = len(self._buffer) - hold
                    self._emit_prose(self._buffer[:cut], content_parts)
                    self._buffer = self._buffer[cut:]
                break

            if self._mode == "hermes":
                close_idx = self._buffer.find(_HERMES_CLOSE)
                if close_idx == -1:
                    break
                inner = self._buffer[len(_HERMES_OPEN) : close_idx]
                raw_block = self._buffer[: close_idx + len(_HERMES_CLOSE)]
                self._buffer = self._buffer[close_idx + len(_HERMES_CLOSE) :]
                calls = _decode_json_calls(inner, self._allowed_names)
                if calls:
                    self._pending_ws = ""
                    tool_deltas.extend(self._to_deltas(calls))
                else:
                    self._emit_prose(raw_block, content_parts)
                self._mode = "prose"
                continue

            # `mistral` and `json` wait until `finish()` so the full payload parses cleanly.
            break

        return "".join(content_parts), tool_deltas

    def finish(self) -> tuple[str, list[ToolCallDelta]]:
        """Flush buffered state at stream end and return final `(content_delta, tool_deltas)`."""
        remaining = self._buffer
        self._buffer = ""
        pending_ws = self._pending_ws
        self._pending_ws = ""

        if not remaining:
            if self._next_index > 0:
                return "", []
            return pending_ws, []

        if self._mode in {"mistral", "json"}:
            parsed_any = parse_tool_calls(
                remaining, allowed_names=self._allowed_names, parser=self._parser
            )
            if parsed_any.tool_calls:
                content = parsed_any.content or ""
                if content and self._emitted_prose and pending_ws:
                    content = pending_ws + content
                return content, self._to_deltas(parsed_any.tool_calls)
            return pending_ws + remaining, []

        # Drop whitespace-only separator between finished tool calls and stream end.
        if self._next_index > 0 and not (pending_ws + remaining).strip():
            return "", []
        return pending_ws + remaining, []
