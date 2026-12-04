"""Pure-Python finite-state machine (FSM) oracle for structured outputs.

This backend needs zero external packages and runs on CPU in tests and base
installs. It compiles regular expressions and common JSON Schemas into a
deterministic finite automaton (DFA), then lazily caches legal token ids per
DFA state.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import deque
from collections.abc import Mapping
from typing import Any

import torch

from mini_infer.engine.structured.backend import (
    CompiledGrammar,
    ConstraintSpec,
    GrammarMatcher,
    extract_vocab,
)

# Printable ASCII plus common whitespace keeps character-class expansion small
# and predictable for negated sets (`[^"\\]`) and `.`.
_ASCII_ALPHABET: tuple[str, ...] = tuple(
    ["\t", "\n", "\r", *(chr(code) for code in range(32, 127))]
)
_DOT_CHARS: frozenset[str] = frozenset(ch for ch in _ASCII_ALPHABET if ch != "\n")
_DIGIT_CHARS: frozenset[str] = frozenset("0123456789")
_WORD_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)
_SPACE_CHARS: frozenset[str] = frozenset(" \t\n\r")
_MAX_DFA_STATES = 4096


# ---- Regex AST -> Thompson NFA -> subset-construction DFA ----


@dataclasses.dataclass(frozen=True)
class _CharSet:
    chars: frozenset[str]


@dataclasses.dataclass(frozen=True)
class _Concat:
    parts: tuple[_Node, ...]


@dataclasses.dataclass(frozen=True)
class _Alt:
    branches: tuple[_Node, ...]


@dataclasses.dataclass(frozen=True)
class _Repeat:
    node: _Node
    min_count: int
    max_count: int | None


_Node = _CharSet | _Concat | _Alt | _Repeat


class _RegexParser:
    """Recursive-descent parser for a clean regular-expression subset."""

    def __init__(self, pattern: str) -> None:
        self._p = pattern
        self._i = 0

    def parse(self) -> _Node:
        node = self._parse_alt()
        if self._i != len(self._p):
            raise ValueError(f"unexpected character {self._p[self._i]!r} at index {self._i}")
        return node

    def _peek(self) -> str | None:
        return self._p[self._i] if self._i < len(self._p) else None

    def _parse_alt(self) -> _Node:
        branches = [self._parse_concat()]
        while self._peek() == "|":
            self._i += 1
            branches.append(self._parse_concat())
        return branches[0] if len(branches) == 1 else _Alt(tuple(branches))

    def _parse_concat(self) -> _Node:
        parts: list[_Node] = []
        while True:
            ch = self._peek()
            if ch is None or ch in "|)":
                break
            parts.append(self._parse_quantified())
        if not parts:
            return _Concat(())
        return parts[0] if len(parts) == 1 else _Concat(tuple(parts))

    def _parse_quantified(self) -> _Node:
        atom = self._parse_atom()
        while True:
            ch = self._peek()
            if ch == "*":
                self._i += 1
                atom = _Repeat(atom, 0, None)
            elif ch == "+":
                self._i += 1
                atom = _Repeat(atom, 1, None)
            elif ch == "?":
                self._i += 1
                atom = _Repeat(atom, 0, 1)
            elif ch == "{":
                atom = self._parse_brace_repeat(atom)
            else:
                break
        return atom

    def _parse_brace_repeat(self, atom: _Node) -> _Node:
        start = self._i
        self._i += 1
        end = self._p.find("}", self._i)
        if end == -1:
            raise ValueError(f"unclosed '{{' at index {start}")
        body = self._p[self._i : end]
        self._i = end + 1
        if "," not in body:
            if not body.isdigit():
                raise ValueError(f"invalid quantifier '{{{body}}}'")
            count = int(body)
            return _Repeat(atom, count, count)
        lo_s, hi_s = body.split(",", 1)
        if not lo_s.isdigit() or (hi_s and not hi_s.isdigit()):
            raise ValueError(f"invalid quantifier '{{{body}}}'")
        lo = int(lo_s)
        hi = int(hi_s) if hi_s else None
        if hi is not None and hi < lo:
            raise ValueError(f"invalid quantifier '{{{body}}}'")
        return _Repeat(atom, lo, hi)

    def _parse_atom(self) -> _Node:
        ch = self._peek()
        if ch is None:
            raise ValueError("unexpected end of regex")
        if ch == "(":
            self._i += 1
            if self._p[self._i : self._i + 2] == "?:":
                self._i += 2
            node = self._parse_alt()
            if self._peek() != ")":
                raise ValueError("unclosed '(' in regex")
            self._i += 1
            return node
        if ch == "[":
            return self._parse_char_class()
        if ch == ".":
            self._i += 1
            return _CharSet(_DOT_CHARS)
        if ch == "\\":
            return _CharSet(self._parse_escape())
        if ch in "*+?{}|)":
            raise ValueError(f"unexpected metacharacter {ch!r} at index {self._i}")
        self._i += 1
        return _CharSet(frozenset({ch}))

    def _parse_escape(self) -> frozenset[str]:
        self._i += 1
        ch = self._peek()
        if ch is None:
            raise ValueError("trailing backslash in regex")
        self._i += 1
        if ch == "d":
            return _DIGIT_CHARS
        if ch == "w":
            return _WORD_CHARS
        if ch == "s":
            return _SPACE_CHARS
        if ch == "n":
            return frozenset({"\n"})
        if ch == "r":
            return frozenset({"\r"})
        if ch == "t":
            return frozenset({"\t"})
        return frozenset({ch})

    def _parse_char_class(self) -> _CharSet:
        self._i += 1
        negated = False
        if self._peek() == "^":
            negated = True
            self._i += 1
        chars: set[str] = set()
        first = True
        while True:
            ch = self._peek()
            if ch is None:
                raise ValueError("unclosed '[' in regex")
            if ch == "]" and not first:
                self._i += 1
                break
            first = False
            if ch == "\\":
                item = self._parse_escape()
                chars.update(item)
                continue
            self._i += 1
            if self._peek() == "-" and self._i + 1 < len(self._p) and self._p[self._i + 1] != "]":
                self._i += 1
                hi = self._p[self._i]
                self._i += 1
                if ord(hi) < ord(ch):
                    raise ValueError(f"invalid character range {ch}-{hi}")
                chars.update(chr(code) for code in range(ord(ch), ord(hi) + 1))
            else:
                chars.add(ch)
        if negated:
            return _CharSet(frozenset(c for c in _ASCII_ALPHABET if c not in chars))
        return _CharSet(frozenset(chars))


class _NFABuilder:
    """Build an epsilon-NFA from a parsed regex AST."""

    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.trans: list[list[tuple[frozenset[str], int]]] = []

    def new_state(self) -> int:
        sid = len(self.eps)
        self.eps.append([])
        self.trans.append([])
        return sid

    def build(self, node: _Node) -> tuple[int, int]:
        if isinstance(node, _CharSet):
            s = self.new_state()
            e = self.new_state()
            self.trans[s].append((node.chars, e))
            return s, e
        if isinstance(node, _Concat):
            if not node.parts:
                s = self.new_state()
                return s, s
            s, cur = self.build(node.parts[0])
            for part in node.parts[1:]:
                ps, pe = self.build(part)
                self.eps[cur].append(ps)
                cur = pe
            return s, cur
        if isinstance(node, _Alt):
            s = self.new_state()
            e = self.new_state()
            for branch in node.branches:
                bs, be = self.build(branch)
                self.eps[s].append(bs)
                self.eps[be].append(e)
            return s, e
        # Repeat: expand mandatory prefix, then optional or unbounded tail.
        parts: list[tuple[int, int]] = [self.build(node.node) for _ in range(node.min_count)]
        if node.max_count is None:
            loop_s = self.new_state()
            loop_e = self.new_state()
            bs, be = self.build(node.node)
            self.eps[loop_s].extend((bs, loop_e))
            self.eps[be].extend((bs, loop_e))
            parts.append((loop_s, loop_e))
        else:
            for _ in range(node.max_count - node.min_count):
                opt_s = self.new_state()
                opt_e = self.new_state()
                bs, be = self.build(node.node)
                self.eps[opt_s].extend((bs, opt_e))
                self.eps[be].append(opt_e)
                parts.append((opt_s, opt_e))
        if not parts:
            s = self.new_state()
            return s, s
        s, cur = parts[0]
        for ps, pe in parts[1:]:
            self.eps[cur].append(ps)
            cur = pe
        return s, cur


@dataclasses.dataclass(frozen=True)
class CharDFA:
    """Character-level DFA pruned to live states that can reach an accept state."""

    start: int
    accept: frozenset[int]
    transitions: tuple[dict[str, int], ...]

    def step_str(self, state: int, text: str) -> int | None:
        """Advance `state` across all characters in `text`, or return None."""
        cur = state
        table = self.transitions
        for ch in text:
            nxt = table[cur].get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur


def compile_regex_dfa(pattern: str) -> CharDFA:
    """Compile a regex pattern into a pruned character-level `CharDFA`."""
    # Strip outer anchors (^ / $) because full-output matching is already anchored.
    cleaned = pattern
    if cleaned.startswith("^"):
        cleaned = cleaned[1:]
    if cleaned.endswith("$") and not cleaned.endswith("\\$"):
        cleaned = cleaned[:-1]
    ast = _RegexParser(cleaned).parse()
    nfa = _NFABuilder()
    start_nfa, accept_nfa = nfa.build(ast)

    def epsilon_closure(states: set[int]) -> frozenset[int]:
        stack = list(states)
        closure = set(states)
        while stack:
            cur = stack.pop()
            for nxt in nfa.eps[cur]:
                if nxt not in closure:
                    closure.add(nxt)
                    stack.append(nxt)
        return frozenset(closure)

    start_set = epsilon_closure({start_nfa})
    state_ids: dict[frozenset[int], int] = {start_set: 0}
    queue: deque[frozenset[int]] = deque([start_set])
    raw_trans: list[dict[str, int]] = []
    raw_accept: set[int] = set()

    while queue:
        cur_set = queue.popleft()
        cur_id = state_ids[cur_set]
        if accept_nfa in cur_set:
            raw_accept.add(cur_id)
        by_char: dict[str, set[int]] = {}
        for s in cur_set:
            for charset, dst in nfa.trans[s]:
                for ch in charset:
                    by_char.setdefault(ch, set()).add(dst)
        edges: dict[str, int] = {}
        for ch, targets in by_char.items():
            nxt_set = epsilon_closure(targets)
            nxt_id = state_ids.get(nxt_set)
            if nxt_id is None:
                if len(state_ids) >= _MAX_DFA_STATES:
                    raise ValueError(
                        f"regex DFA exceeded {_MAX_DFA_STATES} states; use the xgrammar backend"
                    )
                nxt_id = len(state_ids)
                state_ids[nxt_set] = nxt_id
                queue.append(nxt_set)
            edges[ch] = nxt_id
        raw_trans.append(edges)

    # Prune dead states that cannot reach any accept state.
    rev: list[list[int]] = [[] for _ in range(len(raw_trans))]
    for src, edges in enumerate(raw_trans):
        for dst in edges.values():
            rev[dst].append(src)
    live: set[int] = set(raw_accept)
    live_q: deque[int] = deque(raw_accept)
    while live_q:
        cur = live_q.popleft()
        for prev in rev[cur]:
            if prev not in live:
                live.add(prev)
                live_q.append(prev)
    if 0 not in live:
        raise ValueError("regex matches no strings")

    pruned = tuple({ch: dst for ch, dst in edges.items() if dst in live} for edges in raw_trans)
    return CharDFA(start=0, accept=frozenset(raw_accept), transitions=pruned)


# ---- JSON Schema -> Regex compiler ----

_JSON_STRING_RE = r'"[^"\\\n\r\t]*"'
_JSON_INT_RE = r"-?(?:0|[1-9][0-9]*)"
_JSON_NUM_RE = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_JSON_BOOL_RE = r"(?:true|false)"
_JSON_NULL_RE = r"null"
_JSON_PRIMITIVE_RE = f"(?:{_JSON_STRING_RE}|{_JSON_NUM_RE}|{_JSON_BOOL_RE}|{_JSON_NULL_RE})"
_JSON_FLAT_OBJECT_RE = (
    rf"\{{(?: ?{_JSON_STRING_RE} ?: ?{_JSON_PRIMITIVE_RE}"
    rf"(?:, ?{_JSON_STRING_RE} ?: ?{_JSON_PRIMITIVE_RE})*)? ?\}}"
)


def _escape_literal(text: str) -> str:
    return re.escape(text)


def json_schema_to_regex(schema: Mapping[str, Any]) -> str:
    """Translate a non-recursive JSON Schema mapping into a regex string.

    Supports `const`, `enum`, `string`, `integer`, `number`, `boolean`, `null`,
    `array` with `items`, and `object` with `properties` and `required`. Raises
    `ValueError` on unsupported keywords such as `$ref` or `anyOf`.
    """
    for unsupported in ("$ref", "anyOf", "oneOf", "allOf", "not"):
        if unsupported in schema:
            raise ValueError(
                f"PythonFSMBackend does not support JSON Schema keyword {unsupported!r}; "
                "use the xgrammar backend"
            )
    if "const" in schema:
        return _escape_literal(json.dumps(schema["const"], separators=(",", ":")))
    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise ValueError("JSON Schema enum must be a non-empty list")
        branches = [_escape_literal(json.dumps(v, separators=(",", ":"))) for v in values]
        return f"(?:{'|'.join(branches)})"

    schema_type = schema.get("type")
    if schema_type == "string":
        pattern = schema.get("pattern")
        if pattern is not None:
            return rf'"(?:{pattern})"'
        return _JSON_STRING_RE
    if schema_type == "integer":
        return _JSON_INT_RE
    if schema_type == "number":
        return _JSON_NUM_RE
    if schema_type == "boolean":
        return _JSON_BOOL_RE
    if schema_type == "null":
        return _JSON_NULL_RE
    if schema_type == "array":
        items = schema.get("items")
        item_re = _JSON_PRIMITIVE_RE if items is None else json_schema_to_regex(items)
        return rf"\[(?:{item_re}(?:, ?{item_re})*)?\]"
    if schema_type == "object":
        props = schema.get("properties")
        if not props:
            return _JSON_FLAT_OBJECT_RE
        if not isinstance(props, Mapping):
            raise ValueError("JSON Schema properties must be a mapping")
        required = set(schema.get("required", ()))
        if any(name not in required for name in props):
            # Build ordered optional chain while keeping valid comma placement.
            return _object_with_optional_props(props, required)
        fields = [
            rf"{_escape_literal(json.dumps(name))}: ?{json_schema_to_regex(sub)}"
            for name, sub in props.items()
        ]
        return rf"\{{{', ?'.join(fields)}\}}"
    raise ValueError(f"unsupported JSON Schema type: {schema_type!r}")


def _object_with_optional_props(
    props: Mapping[str, Any],
    required: set[str],
) -> str:
    """Build a regex for an object whose fields can include optional keys."""
    items = [
        (
            name in required,
            rf"{_escape_literal(json.dumps(name))}: ?{json_schema_to_regex(sub)}",
        )
        for name, sub in props.items()
    ]
    # Emit each prefix of optional keys cleanly: for small schemas (<= 8 keys),
    # enumerate valid subsets in property order to avoid invalid leading commas.
    if len(items) > 8:
        raise ValueError(
            "PythonFSMBackend supports at most 8 properties with optional keys; "
            "use the xgrammar backend"
        )
    branches: list[str] = []
    n = len(items)
    for mask in range(1 << n):
        chosen: list[str] = []
        ok = True
        for i, (is_req, field_re) in enumerate(items):
            present = bool(mask & (1 << i))
            if is_req and not present:
                ok = False
                break
            if present:
                chosen.append(field_re)
        if ok:
            branches.append(rf"\{{{', ?'.join(chosen)}\}}")
    return f"(?:{'|'.join(branches)})"


# ---- Compiled grammar & stateful matcher ----


class CompiledRegexFSM:
    """`CompiledGrammar` backed by a `CharDFA` and lazy per-state token index."""

    def __init__(
        self,
        dfa: CharDFA,
        vocab: list[str],
        eos_token_id: int | None,
    ) -> None:
        self._dfa = dfa
        self._vocab = vocab
        self._vocab_size = len(vocab)
        self._eos_token_id = eos_token_id
        # Lazily populated per visited DFA state: token_id -> next_dfa_state.
        self._state_transitions: dict[int, dict[int, int]] = {}
        self._state_masks: dict[int, torch.Tensor] = {}

    def transitions_for(self, state: int) -> dict[int, int]:
        """Return `{token_id: next_state}` for all legal non-EOS tokens at `state`."""
        cached = self._state_transitions.get(state)
        if cached is not None:
            return cached
        edges: dict[int, int] = {}
        step_str = self._dfa.step_str
        for token_id, piece in enumerate(self._vocab):
            if not piece:
                continue
            nxt = step_str(state, piece)
            if nxt is not None:
                edges[token_id] = nxt
        self._state_transitions[state] = edges
        return edges

    def allowed_mask(self, state: int) -> torch.Tensor:
        """Return a cached CPU bool mask of shape `(vocab_size,)` for `state`."""
        cached = self._state_masks.get(state)
        if cached is not None:
            return cached
        mask = torch.zeros(self._vocab_size, dtype=torch.bool)
        for token_id in self.transitions_for(state):
            mask[token_id] = True
        if self._eos_token_id is not None and state in self._dfa.accept:
            mask[self._eos_token_id] = True
        self._state_masks[state] = mask
        return mask

    def is_accept(self, state: int) -> bool:
        return state in self._dfa.accept

    @property
    def eos_token_id(self) -> int | None:
        return self._eos_token_id

    @property
    def start_state(self) -> int:
        return self._dfa.start

    def new_matcher(self) -> GrammarMatcher:
        return _RegexFSMMatcher(self)


class _RegexFSMMatcher:
    """Stateful per-request matcher walking a `CompiledRegexFSM`."""

    def __init__(self, compiled: CompiledRegexFSM) -> None:
        self._compiled = compiled
        self._state = compiled.start_state
        self._terminated = False

    def accept_token(self, token_id: int) -> bool:
        if self._terminated:
            return False
        if token_id == self._compiled.eos_token_id and self._compiled.is_accept(self._state):
            self._terminated = True
            return True
        nxt = self._compiled.transitions_for(self._state).get(token_id)
        if nxt is None:
            return False
        self._state = nxt
        return True

    def is_terminated(self) -> bool:
        if self._terminated:
            return True
        return self._compiled.is_accept(self._state) and not self._compiled.transitions_for(
            self._state
        )

    def apply_bitmask(self, logits: torch.Tensor) -> torch.Tensor:
        if self._terminated:
            masked = torch.full_like(logits, float("-inf"))
            if self._compiled.eos_token_id is not None:
                masked[self._compiled.eos_token_id] = logits[self._compiled.eos_token_id]
            return masked
        cpu_mask = self._compiled.allowed_mask(self._state)
        vocab = logits.shape[0]
        if cpu_mask.shape[0] < vocab:
            padded = torch.zeros(vocab, dtype=torch.bool)
            padded[: cpu_mask.shape[0]] = cpu_mask
            cpu_mask = padded
        elif cpu_mask.shape[0] > vocab:
            cpu_mask = cpu_mask[:vocab]
        mask = cpu_mask.to(device=logits.device, non_blocking=logits.is_cuda)
        return logits.masked_fill(~mask, float("-inf"))


class PythonFSMBackend:
    """Pure-Python `GrammarBackend` oracle with compiled-grammar caching."""

    def __init__(self, tokenizer: Any) -> None:
        vocab, eos_id, _ = extract_vocab(tokenizer)
        self._vocab = vocab
        self._eos_id = eos_id
        self._cache: dict[tuple[str, str], CompiledRegexFSM] = {}

    @property
    def name(self) -> str:
        return "fsm"

    def compile(self, spec: ConstraintSpec) -> CompiledGrammar:
        key = spec.cache_key()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if spec.kind == "regex":
            assert spec.regex is not None
            pattern = spec.regex
        elif spec.kind == "json_object":
            pattern = _JSON_FLAT_OBJECT_RE
        else:
            assert spec.json_schema is not None
            pattern = json_schema_to_regex(spec.json_schema)
        dfa = compile_regex_dfa(pattern)
        compiled = CompiledRegexFSM(dfa, self._vocab, self._eos_id)
        self._cache[key] = compiled
        return compiled
