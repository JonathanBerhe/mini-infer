"""OpenAI tool-call extraction for non-streaming and streaming chat responses.

See ADR-070. Supports Hermes and Qwen `<tool_call>...</tool_call>` blocks,
Mistral `[TOOL_CALLS]` JSON arrays, and raw JSON calls matching a declared tool
name. Malformed tool blocks fall back to plain text so no output is dropped.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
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
_HERMES_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_MISTRAL_OPEN = "[TOOL_CALLS]"
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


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


def _decode_json_calls(raw: str, allowed_names: Collection[str]) -> list[ToolCall]:
    """Decode one JSON object or list of objects into `ToolCall` items."""
    text = raw.strip()
    fence = _FENCE_RE.match(text)
    if fence is not None:
        text = fence.group(1).strip()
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
    matches = list(_HERMES_RE.finditer(text))
    if not matches:
        return None
    calls: list[ToolCall] = []
    kept_parts: list[str] = []
    cursor = 0
    for match in matches:
        kept_parts.append(text[cursor : match.start()])
        block_calls = _decode_json_calls(match.group(1), allowed_names)
        if block_calls:
            calls.extend(block_calls)
        else:
            # Keep malformed blocks in content so no model output is lost.
            kept_parts.append(match.group(0))
        cursor = match.end()
    kept_parts.append(text[cursor:])
    if not calls:
        return None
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
    that could start `<tool_call>` or `[TOOL_CALLS]`. Each Hermes tool block
    emits its `ToolCallDelta` as soon as `</tool_call>` arrives.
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
                        idx = self._buffer.find(_MISTRAL_OPEN)
                        if idx > 0:
                            content_parts.append(self._buffer[:idx])
                        self._buffer = self._buffer[idx:]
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
                    prefix = self._buffer[:earliest_idx]
                    if prefix and not (self._next_index > 0 and not prefix.strip()):
                        content_parts.append(prefix)
                    self._buffer = self._buffer[earliest_idx:]
                    self._mode = "hermes" if earliest_tag == _HERMES_OPEN else "mistral"
                    continue
                hold = _longest_tag_prefix(self._buffer, self._open_tags)
                if hold == 0:
                    if self._buffer:
                        content_parts.append(self._buffer)
                        self._buffer = ""
                elif len(self._buffer) > hold:
                    cut = len(self._buffer) - hold
                    content_parts.append(self._buffer[:cut])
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
                    tool_deltas.extend(self._to_deltas(calls))
                else:
                    content_parts.append(raw_block)
                self._mode = "prose"
                continue

            # `mistral` and `json` wait until `finish()` so the full JSON payload parses cleanly.
            break

        return "".join(content_parts), tool_deltas

    def finish(self) -> tuple[str, list[ToolCallDelta]]:
        """Flush buffered state at stream end and return final `(content_delta, tool_deltas)`."""
        if not self._buffer:
            return "", []
        remaining = self._buffer
        self._buffer = ""

        if self._mode == "mistral":
            parsed = _parse_mistral(remaining, self._allowed_names)
            if parsed is not None:
                return parsed.content or "", self._to_deltas(parsed.tool_calls)
            return remaining, []

        if self._mode == "json":
            # In case a raw JSON prefix turned out to contain a Mistral or Hermes tag.
            parsed_any = parse_tool_calls(
                remaining, allowed_names=self._allowed_names, parser=self._parser
            )
            if parsed_any.tool_calls:
                return parsed_any.content or "", self._to_deltas(parsed_any.tool_calls)
            return remaining, []

        # Drop whitespace-only separator between finished tool calls and stream end.
        if self._next_index > 0 and not remaining.strip():
            return "", []
        return remaining, []
