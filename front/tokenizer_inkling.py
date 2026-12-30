#!/usr/bin/env python3
"""Pure-Python Inkling-2 GGUF Tokenizer & Chat Template Renderer.

Loads tokenizer.ggml.tokens, tokenizer.ggml.token_type, tokenizer.ggml.merges,
tokenizer.ggml.eos_token_id (200006), and tokenizer.chat_template directly from
any Inkling-2-Mini GGUF file — zero external tokenizer.json or tiktoken files!

Matches llama.cpp's `tokenizer_pre == "inkling2"` rules:
  - GPT-4o pre-tokenization (uses `regex` if installed, else exact pure-Python
    Unicode category scanner via stdlib `unicodedata` — zero hard deps)
  - GPT-2 byte-level BPE with `ignore_merges = True`
  - Special tokens (`token_type == 3`) partitioned before BPE
  - Inkling-2 `effort_map`: none, minimal, low, medium, high, xhigh, max
  - Renders `tokenizer.chat_template` via `jinja2` (with HF `{% generation %}`
    extension + `raise_exception` + `tojson` kwargs), with exact stdlib fallback.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import regex as _re_unicode  # type: ignore
except ImportError:
    _re_unicode = None

try:
    import jinja2  # type: ignore
    from jinja2 import nodes as _j2_nodes
    from jinja2.ext import Extension as _J2Extension
except ImportError:
    jinja2 = None
    _j2_nodes = None
    _J2Extension = object  # type: ignore


# ---------------------------------------------------------------------------
# Inkling-2 Constants & Special Token Protocol
# ---------------------------------------------------------------------------

EFFORT_MAP: Dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

ROLE_TOKEN: Dict[str, str] = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}

SPECIAL_EOS_DEFAULT = 200006
SPECIAL_END_MESSAGE = "<|end_message|>"
SPECIAL_MODEL_END = "<|content_model_end_sampling|>"
SPECIAL_CONTENT_TEXT = "<|content_text|>"
SPECIAL_CONTENT_THINKING = "<|content_thinking|>"
SPECIAL_CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
SPECIAL_CONTENT_TOOL_TEXT = "<|content_invoke_tool_text|>"
SPECIAL_MESSAGE_MODEL = "<|message_model|>"

# Exact GPT-4o pre-tokenization pattern from llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GPT4O)
_GPT4O_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_GPT4O_REGEX = _re_unicode.compile(_GPT4O_PATTERN) if _re_unicode is not None else None


# ---------------------------------------------------------------------------
# Exact Pure-Python GPT-4o Unicode Pre-Tokenizer (Zero-Dep Fallback)
# ---------------------------------------------------------------------------

def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_upper_or_other_l(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat in ("Lu", "Lt", "Lm", "Lo") or cat[0] == "M"


def _is_lower_or_other_l(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat in ("Ll", "Lm", "Lo") or cat[0] == "M"


_CONTRACTIONS = ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d")


def _match_contraction(text: str, pos: int) -> int:
    if pos >= len(text) or text[pos] != "'":
        return 0
    low3 = text[pos : pos + 3].lower()
    for c in ("'re", "'ve", "'ll"):
        if low3 == c:
            return 3
    low2 = text[pos : pos + 2].lower()
    for c in ("'s", "'t", "'m", "'d"):
        if low2 == c:
            return 2
    return 0


def _pretokenize_gpt4o_pure(text: str) -> List[str]:
    """Exact pure-Python implementation of the GPT-4o pre-tokenizer regex."""
    n = len(text)
    out: List[str] = []
    i = 0

    while i < n:
        ch = text[i]

        # Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
        # Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
        matched_word = False
        prefix_ok = ch not in ("\r", "\n") and not _is_letter(ch) and not _is_number(ch)
        for has_prefix in ((True, False) if prefix_ok else (False,)):
            start = i + 1 if has_prefix else i
            if start >= n:
                continue
            # Try Alt 1 first: upper_or_other* then lower_or_other+
            # Because Lm/Lo/M appear in both sets, greedy matching of the first class
            # may need to back off so the second class matches at least 1 char.
            j = start
            while j < n and _is_upper_or_other_l(text[j]):
                j += 1
            # Backtrack j down to start to find the leftmost greedy Alt 1 match
            k_best = -1
            for split in range(j, start - 1, -1):
                if split < n and _is_lower_or_other_l(text[split]):
                    k = split
                    while k < n and _is_lower_or_other_l(text[k]):
                        k += 1
                    k += _match_contraction(text, k)
                    k_best = k
                    break
            if k_best > start:
                out.append(text[i:k_best])
                i = k_best
                matched_word = True
                break
            # Try Alt 2: upper_or_other+ then lower_or_other*
            if j > start:
                k = j
                while k < n and _is_lower_or_other_l(text[k]):
                    k += 1
                k += _match_contraction(text, k)
                out.append(text[i:k])
                i = k
                matched_word = True
                break
        if matched_word:
            continue

        # Alt 3: \p{N}{1,3}
        if _is_number(ch):
            j = i + 1
            while j < n and j - i < 3 and _is_number(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        start4 = i + 1 if (ch == " " and i + 1 < n) else i
        c4 = text[start4]
        if (not c4.isspace()) and (not _is_letter(c4)) and (not _is_number(c4)):
            j = start4 + 1
            while j < n:
                cj = text[j]
                if cj.isspace() or _is_letter(cj) or _is_number(cj):
                    break
                j += 1
            while j < n and text[j] in ("\r", "\n", "/"):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # Alt 5: \s*[\r\n]+
        if ch.isspace():
            j = i
            last_nl = -1
            while j < n and text[j].isspace():
                if text[j] in ("\r", "\n"):
                    last_nl = j + 1
                j += 1
            if last_nl != -1:
                out.append(text[i:last_nl])
                i = last_nl
                continue
            # Alt 6: \s+(?!\S)
            if j < n and j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
                continue
            # Alt 7: \s+
            out.append(text[i:j])
            i = j
            continue

        # Fallback single char (should be unreachable)
        out.append(ch)
        i += 1

    return out


def pretokenize_gpt4o(text: str) -> List[str]:
    if not text:
        return []
    if _GPT4O_REGEX is not None:
        return _GPT4O_REGEX.findall(text)
    return _pretokenize_gpt4o_pure(text)


# ---------------------------------------------------------------------------
# GPT-2 Byte <-> Unicode Table
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


@lru_cache(maxsize=1)
def _unicode_to_bytes() -> Dict[str, int]:
    return {v: k for k, v in _bytes_to_unicode().items()}


# ---------------------------------------------------------------------------
# Pure-Python GGUF Metadata Reader (Selective — Skips Tensor Data)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_WANTED_KV_KEYS = frozenset({
    "general.architecture",
    "general.name",
    "general.basename",
    "general.size_label",
    "inkling2_loop.context_length",
    "inkling2_loop.vocab_size",
    "inkling2_loop.vocab_size_unpadded",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.chat_template",
})


def read_gguf_tokenizer_kv(gguf_path: str) -> Dict[str, Any]:
    """Read tokenizer and basic model metadata directly from a GGUF header."""
    if not os.path.isfile(gguf_path):
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    kv: Dict[str, Any] = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv["_gguf_version"] = ver
        kv["_n_tensors"] = n_tensors
        kv["_file_size_bytes"] = os.path.getsize(gguf_path)

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        def skip_str() -> None:
            (slen,) = struct.unpack("<Q", f.read(8))
            f.seek(slen, os.SEEK_CUR)

        def read_val(vtype: int) -> Any:
            if vtype in _GGUF_SCALAR_FMT:
                fmt, sz = _GGUF_SCALAR_FMT[vtype]
                return struct.unpack(fmt, f.read(sz))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype in _GGUF_SCALAR_FMT:
                    fmt, sz = _GGUF_SCALAR_FMT[etype]
                    raw = f.read(sz * count)
                    return list(struct.unpack("<" + fmt[1] * count, raw))
                if etype == 8:
                    return [read_str() for _ in range(count)]
                return [read_val(etype) for _ in range(count)]
            raise ValueError(f"Unsupported GGUF value type: {vtype}")

        def skip_val(vtype: int) -> None:
            if vtype in _GGUF_SCALAR_FMT:
                f.seek(_GGUF_SCALAR_FMT[vtype][1], os.SEEK_CUR)
                return
            if vtype == 8:
                skip_str()
                return
            if vtype == 9:
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype in _GGUF_SCALAR_FMT:
                    f.seek(_GGUF_SCALAR_FMT[etype][1] * count, os.SEEK_CUR)
                    return
                if etype == 8:
                    for _ in range(count):
                        skip_str()
                    return
                for _ in range(count):
                    skip_val(etype)
                return
            raise ValueError(f"Unsupported GGUF value type: {vtype}")

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key in _WANTED_KV_KEYS:
                kv[key] = read_val(vtype)
            else:
                skip_val(vtype)

    return kv


# ---------------------------------------------------------------------------
# Jinja2 Chat Template Support (HF `{% generation %}` + `tojson` kwargs)
# ---------------------------------------------------------------------------

if jinja2 is not None:
    class _GenerationExtension(_J2Extension):  # type: ignore[misc]
        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return _j2_nodes.Scope(body, lineno=lineno)


def _tojson_hf(value: Any, sort_keys: bool = False, separators: Optional[Tuple[str, str]] = None, **kwargs: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=separators, **kwargs)


def _build_jinja_env() -> Any:
    if jinja2 is None:
        return None
    env = jinja2.Environment(
        extensions=[_GenerationExtension],
        keep_trailing_newline=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )
    def _raise_exception(msg: str) -> None:
        raise ValueError(str(msg))
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = _tojson_hf
    return env


def resolve_reasoning_effort(reasoning_effort: Union[str, float, int, None]) -> float:
    """Validate and resolve Inkling-2 reasoning_effort to [0.0, 0.99]."""
    if reasoning_effort is None:
        return 0.9
    if isinstance(reasoning_effort, str):
        key = reasoning_effort.strip().lower()
        if key in ("auto",):
            return 0.9
        if key not in EFFORT_MAP:
            raise ValueError(
                f"Unknown reasoning_effort: {reasoning_effort!r} "
                f"(valid: {', '.join(EFFORT_MAP.keys())} or float in [0.0, 0.99])"
            )
        return EFFORT_MAP[key]
    num = float(reasoning_effort)
    if num < 0.0 or num > 0.99:
        raise ValueError(f"reasoning_effort must be in [0.0, 0.99], got {num}")
    return num


def _render_inkling2_fallback(
    messages: Sequence[Dict[str, Any]],
    reasoning_effort: Union[str, float, int, None] = "high",
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Exact stdlib fallback matching Inkling-2-Mini GGUF `tokenizer.chat_template`."""
    num = resolve_reasoning_effort(reasoning_effort)
    eff_str = "0" if num == 0.0 else str(num)
    effort_block = f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"

    parts: List[str] = []
    if tools:
        specs = []
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            specs.append({
                "description": fn.get("description") or "",
                "name": fn["name"],
                "parameters": fn.get("parameters") or {},
                "type": tool.get("type") or "function",
            })
        parts.append(
            "<|message_system|>tool_declare<|content_xml|>"
            + json.dumps(specs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "<|end_message|>"
        )

    effort_emitted = False
    for msg in messages:
        role = msg.get("role", "")
        if role not in ROLE_TOKEN:
            raise ValueError(f"Unknown message role: {role!r}")
        if not effort_emitted and role != "system":
            parts.append(effort_block)
            effort_emitted = True

        header = ROLE_TOKEN[role]
        if role == "tool":
            if msg.get("name"):
                header += str(msg["name"])
            elif msg.get("tool_call_id"):
                tcid = msg["tool_call_id"]
                for prev in messages:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if tc.get("id") == tcid and tc.get("function", {}).get("name"):
                                header += str(tc["function"]["name"])
        elif role == "assistant" and msg.get("name"):
            header += str(msg["name"])

        if role == "assistant" and msg.get("reasoning_content"):
            parts.append(f"{header}<|content_thinking|>{msg['reasoning_content']}<|end_message|>")

        content = msg.get("content")
        if isinstance(content, str) and (
            content or not (role == "assistant" and (msg.get("tool_calls") or msg.get("reasoning_content")))
        ):
            parts.append(f"{header}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    parts.append(f"{header}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text"):
                        text_part = part.get("text") if isinstance(part.get("text"), str) else ""
                        parts.append(f"{header}<|content_text|>{text_part}<|end_message|>")
                    elif ptype in ("image", "input_image", "image_url"):
                        if role not in ("user", "tool"):
                            raise ValueError("Image content is only supported for user and tool messages")
                        parts.append(f"{header}<|content_image|><|unused_200054|><|end_message|>")
                    elif ptype in ("audio", "input_audio", "audio_url"):
                        raise ValueError("Inkling 2 does not accept audio input")
                    else:
                        raise ValueError(f"Unsupported content part type: {ptype}")

        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                fname = fn.get("name")
                if not isinstance(fname, str):
                    raise ValueError("tool call function name must be a string")
                if msg.get("name") and msg["name"] != fname:
                    raise ValueError(f"assistant name {msg['name']} does not match its tool call {fname}")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be an object")
                arg_pairs = ",".join(
                    json.dumps(k, ensure_ascii=False)
                    + ":"
                    + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    for k, v in sorted(args.items(), key=lambda kv: kv[0])
                )
                parts.append(
                    f"<|message_model|>{fname}<|content_invoke_tool_json|>"
                    f'{{"name":{json.dumps(fname, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},'
                    f'"args":{{{arg_pairs}}}}}<|end_message|>'
                )

        if role == "assistant":
            parts.append(SPECIAL_MODEL_END)

    if not effort_emitted:
        parts.append(effort_block)

    if add_generation_prompt and not tools and num == 0.0:
        parts.append(SPECIAL_MESSAGE_MODEL + SPECIAL_CONTENT_TEXT)

    return "".join(parts)


# ---------------------------------------------------------------------------
# Streaming Inkling-2 Channel Parser (Thinking / Content / Tool Calls)
# ---------------------------------------------------------------------------

@dataclass
class InklingParseEvent:
    kind: str  # "thinking", "content", "tool_call", "stop"
    text: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)


class InklingStreamParser:
    """Incrementally parses Inkling-2 generated special tokens into OpenAI deltas.

    Inkling-2 emits messages framed by control tokens:
      <|message_model|><|content_thinking|> ... <|end_message|>
      <|message_model|><|content_text|> ... <|end_message|>
      <|message_model|>fn_name<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
      <|content_model_end_sampling|>
    """

    def __init__(self, tokenizer: "InklingTokenizer", initial_mode: str = "header") -> None:
        self.tok = tokenizer
        self.mode: str = initial_mode  # header | thinking | text | tool_json | tool_text | done
        self.header_buf: str = ""
        self.tool_buf: str = ""
        self._byte_buf = bytearray()
        self.in_thinking: bool = False
        self.thinking_tokens: int = 0
        self.content_tokens: int = 0
        self.tool_calls: List[Dict[str, Any]] = []

    def _flush_bytes(self) -> str:
        if not self._byte_buf:
            return ""
        # Decode complete UTF-8 prefix, keeping incomplete trailing sequence buffered
        raw = bytes(self._byte_buf)
        for trim in range(0, min(4, len(raw))):
            end = len(raw) - trim
            try:
                text = raw[:end].decode("utf-8")
                self._byte_buf = bytearray(raw[end:])
                return text
            except UnicodeDecodeError:
                continue
        # Fallback if invalid byte sequence
        text = raw.decode("utf-8", errors="replace")
        self._byte_buf.clear()
        return text

    def _force_flush_bytes(self) -> str:
        if not self._byte_buf:
            return ""
        text = self._byte_buf.decode("utf-8", errors="replace")
        self._byte_buf.clear()
        return text

    def feed_token(self, token_id: int) -> List[InklingParseEvent]:
        events: List[InklingParseEvent] = []
        if token_id == self.tok.eos_token_id or token_id == self.tok.eot_token_id:
            tail = self._force_flush_bytes()
            if tail:
                if self.mode == "thinking":
                    events.append(InklingParseEvent("thinking", tail))
                elif self.mode == "text":
                    events.append(InklingParseEvent("content", tail))
            self.mode = "done"
            self.in_thinking = False
            events.append(InklingParseEvent("stop"))
            return events

        piece = self.tok.id_to_token(token_id)
        if token_id in self.tok.special_ids:
            tail = self._force_flush_bytes()
            if tail:
                if self.mode == "thinking":
                    events.append(InklingParseEvent("thinking", tail))
                elif self.mode == "text":
                    events.append(InklingParseEvent("content", tail))
                elif self.mode == "tool_json":
                    self.tool_buf += tail

            if piece == SPECIAL_MESSAGE_MODEL:
                self.mode = "header"
                self.header_buf = ""
                self.in_thinking = False
            elif piece == SPECIAL_CONTENT_THINKING:
                self.mode = "thinking"
                self.in_thinking = True
            elif piece == SPECIAL_CONTENT_TEXT:
                self.mode = "text"
                self.in_thinking = False
            elif piece in (SPECIAL_CONTENT_TOOL_JSON, SPECIAL_CONTENT_TOOL_TEXT):
                self.mode = "tool_json"
                self.tool_buf = ""
                self.in_thinking = False
            elif piece == SPECIAL_END_MESSAGE:
                if self.mode == "tool_json" and self.tool_buf.strip():
                    ev = self._parse_tool_payload(self.tool_buf.strip(), self.header_buf.strip())
                    if ev is not None:
                        events.append(ev)
                self.mode = "header"
                self.header_buf = ""
                self.tool_buf = ""
                self.in_thinking = False
            elif piece == SPECIAL_MODEL_END:
                self.mode = "done"
                self.in_thinking = False
                events.append(InklingParseEvent("stop"))
            return events

        # Regular BPE token -> convert GPT-2 unicode chars back to raw UTF-8 bytes
        self._byte_buf.extend(self.tok.token_to_bytes(token_id))
        chunk = self._flush_bytes()

        if self.mode == "thinking":
            self.thinking_tokens += 1
            if chunk:
                events.append(InklingParseEvent("thinking", chunk))
        elif self.mode == "text":
            self.content_tokens += 1
            if chunk:
                events.append(InklingParseEvent("content", chunk))
        elif self.mode == "tool_json":
            if chunk:
                self.tool_buf += chunk
        elif self.mode == "header":
            # In Inkling-2, assistant tool calls put function name between <|message_model|>
            # and <|content_invoke_tool_json|>. If generation started directly without
            # <|content_text|>, treat unexpected non-header text cleanly once unambiguous.
            if chunk:
                self.header_buf += chunk
        return events

    def finish(self) -> List[InklingParseEvent]:
        events: List[InklingParseEvent] = []
        tail = self._force_flush_bytes()
        if tail:
            if self.mode == "thinking":
                events.append(InklingParseEvent("thinking", tail))
            elif self.mode == "text":
                events.append(InklingParseEvent("content", tail))
            elif self.mode == "tool_json":
                self.tool_buf += tail
        if self.mode == "tool_json" and self.tool_buf.strip():
            ev = self._parse_tool_payload(self.tool_buf.strip(), self.header_buf.strip())
            if ev is not None:
                events.append(ev)
            self.tool_buf = ""
        elif self.mode == "header" and self.header_buf:
            # Plain fallback if raw continuation produced text without a <|content_text|> tag
            events.append(InklingParseEvent("content", self.header_buf))
            self.header_buf = ""
        return events

    def _parse_tool_payload(self, raw: str, fallback_name: str) -> Optional[InklingParseEvent]:
        cleaned = raw.strip()
        # Strip accidental markdown JSON code fences
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        obj = None
        for candidate in (
            cleaned,
            re.sub(r",\s*([}\]])", r"\1", cleaned),
        ):
            try:
                obj = json.loads(candidate)
                break
            except json.JSONDecodeError:
                pass
        if obj is None:
            # Extract outermost JSON object if wrapped by stray prose
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if m:
                try:
                    obj = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
                except json.JSONDecodeError:
                    obj = None
        if isinstance(obj, dict):
            name = str(obj.get("name") or fallback_name or "tool")
            args = obj.get("args")
            if args is None:
                args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {"value": args}
            self.tool_calls.append({"name": name, "arguments": args})
            return InklingParseEvent("tool_call", text=raw, tool_name=name, tool_args=args)
        return InklingParseEvent("content", raw)


# ---------------------------------------------------------------------------
# InklingTokenizer
# ---------------------------------------------------------------------------

class InklingTokenizer:
    """Self-contained Inkling-2 BPE tokenizer loaded directly from a GGUF file."""

    def __init__(self, gguf_path: str) -> None:
        self.gguf_path = gguf_path
        kv = read_gguf_tokenizer_kv(gguf_path)

        tokens: List[str] = kv.get("tokenizer.ggml.tokens") or []
        if not tokens:
            raise ValueError(f"Missing tokenizer.ggml.tokens in {gguf_path}")

        merges_raw: List[str] = kv.get("tokenizer.ggml.merges") or []
        token_types: List[int] = kv.get("tokenizer.ggml.token_type") or [1] * len(tokens)

        self.model_name: str = str(kv.get("general.name") or os.path.basename(gguf_path))
        self.architecture: str = str(kv.get("general.architecture") or "inkling2_loop")
        self.pre_type: str = str(kv.get("tokenizer.ggml.pre") or "inkling2")
        self.tokens: List[str] = tokens
        self.token_types: List[int] = token_types
        self.vocab_size: int = len(tokens)
        self.eos_token_id: int = int(kv.get("tokenizer.ggml.eos_token_id", SPECIAL_EOS_DEFAULT))
        self.eot_token_id: int = int(kv.get("tokenizer.ggml.eot_token_id", self.eos_token_id))
        self.pad_token_id: int = int(kv.get("tokenizer.ggml.padding_token_id", 199999))
        self.add_bos_token: bool = bool(kv.get("tokenizer.ggml.add_bos_token", False))
        self.chat_template: str = str(kv.get("tokenizer.chat_template") or "")
        self.ignore_merges: bool = self.pre_type in ("inkling2", "granite-embed-multi-97m")

        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(tokens)}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, line in enumerate(merges_raw):
            sp = line.find(" ")
            if sp > 0:
                self.bpe_ranks[(line[:sp], line[sp + 1 :])] = rank

        self.b2u = _bytes_to_unicode()
        self.u2b = _unicode_to_bytes()

        # Special tokens (token_type == 3, e.g. <|message_user|>, <|content_thinking|>, etc.)
        self.special_tokens: Dict[str, int] = {}
        self.special_ids: Dict[int, str] = {}
        for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
            if ttype == 3:
                self.special_tokens[tok] = idx
                self.special_ids[idx] = tok

        if self.special_tokens:
            # Longest-first alternation so special tokens never split prematurely
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("|".join(re.escape(t) for t in ordered))
        else:
            self._special_re = None

        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}
        self._token_bytes_cache: Dict[int, bytes] = {}

        self._jinja_env = _build_jinja_env()
        self._compiled_template = None
        if self._jinja_env is not None and self.chat_template:
            try:
                self._compiled_template = self._jinja_env.from_string(self.chat_template)
            except Exception:
                self._compiled_template = None

    def id_to_token(self, token_id: int) -> str:
        if 0 <= token_id < self.vocab_size:
            return self.tokens[token_id]
        return ""

    def token_to_bytes(self, token_id: int) -> bytes:
        cached = self._token_bytes_cache.get(token_id)
        if cached is not None:
            return cached
        tok = self.id_to_token(token_id)
        if token_id in self.special_ids:
            b = tok.encode("utf-8")
        else:
            b = bytes(self.u2b[ch] for ch in tok if ch in self.u2b)
        self._token_bytes_cache[token_id] = b
        return b

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached

        if self.ignore_merges and token in self.token_to_id:
            res = (token,)
            if len(self._bpe_cache) < 131072:
                self._bpe_cache[token] = res
            return res

        word: List[str] = list(token)
        if len(word) <= 1:
            return tuple(word)

        ranks = self.bpe_ranks
        while len(word) > 1:
            best_rank = 1 << 60
            best_pair: Optional[Tuple[str, str]] = None
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        if len(self._bpe_cache) < 131072:
            self._bpe_cache[token] = res
        return res

    def _encode_ordinary(self, text: str) -> List[int]:
        ids: List[int] = []
        b2u = self.b2u
        t2i = self.token_to_id
        for piece in pretokenize_gpt4o(text):
            encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
            for sym in self._bpe(encoded):
                tid = t2i.get(sym)
                if tid is not None:
                    ids.append(tid)
                else:
                    # Byte-level fallback (always present in GPT-2 vocab)
                    for ch in sym:
                        cid = t2i.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def encode(self, text: str, parse_special: bool = True) -> List[int]:
        if not text:
            return []
        if not parse_special or self._special_re is None:
            return self._encode_ordinary(text)

        ids: List[int] = []
        pos = 0
        for m in self._special_re.finditer(text):
            start, end = m.span()
            if start > pos:
                ids.extend(self._encode_ordinary(text[pos:start]))
            ids.append(self.special_tokens[m.group(0)])
            pos = end
        if pos < len(text):
            ids.extend(self._encode_ordinary(text[pos:]))
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid in self.special_ids:
                flush()
                if not skip_special:
                    out_parts.append(self.special_ids[tid])
            elif 0 <= tid < self.vocab_size:
                byte_buf.extend(self.token_to_bytes(tid))
        flush()
        return "".join(out_parts)

    def render_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        reasoning_effort: Union[str, float, int, None] = "high",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
    ) -> str:
        """Render OpenAI messages using the GGUF's Inkling-2 chat template."""
        # Normalize tool_calls arguments from JSON string -> dict as required by template
        norm_msgs: List[Dict[str, Any]] = []
        for m in messages:
            mc = dict(m)
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                norm_tcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc)
                    fn = dict(tcc.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
                    elif args is None:
                        fn["arguments"] = {}
                    tcc["function"] = fn
                    norm_tcs.append(tcc)
                mc["tool_calls"] = norm_tcs
            norm_msgs.append(mc)

        # Normalize effort: accept "auto" -> "high" (0.9) and validate
        eff_arg: Union[str, float]
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "auto":
            eff_arg = "high"
        elif reasoning_effort is None:
            eff_arg = "high"
        else:
            resolve_reasoning_effort(reasoning_effort)  # validate early
            eff_arg = reasoning_effort

        if self._compiled_template is not None:
            rendered = self._compiled_template.render(
                messages=norm_msgs,
                reasoning_effort=eff_arg,
                tools=list(tools) if tools else None,
                add_generation_prompt=add_generation_prompt,
            )
            # Inkling-2's official template ends cleanly after the last user <|end_message|>.
            # When reasoning_effort == 0.0 ("none" / enable_thinking=false) and no tools are declared,
            # prefill <|message_model|><|content_text|> so the model enters the final answer channel
            # immediately without spending tokens in <|content_thinking|>.
            if add_generation_prompt and not tools and resolve_reasoning_effort(eff_arg) == 0.0:
                rendered += SPECIAL_MESSAGE_MODEL + SPECIAL_CONTENT_TEXT
            return rendered

        return _render_inkling2_fallback(
            norm_msgs,
            reasoning_effort=eff_arg,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )

    def encode_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        reasoning_effort: Union[str, float, int, None] = "high",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
    ) -> List[int]:
        prompt = self.render_chat(
            messages=messages,
            reasoning_effort=reasoning_effort,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )
        return self.encode(prompt, parse_special=True)


# ---------------------------------------------------------------------------
# Self-Test CLI
# ---------------------------------------------------------------------------

def run_self_test(gguf_path: str) -> int:
    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" ({detail})" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" ({detail})" if detail else ""))

    tok = InklingTokenizer(gguf_path)
    check(
        "GGUF tokenizer loaded",
        tok.vocab_size == 200058 and len(tok.bpe_ranks) > 400000 and bool(tok.chat_template),
        f"vocab={tok.vocab_size}, merges={len(tok.bpe_ranks)}, pre={tok.pre_type}, jinja2={tok._compiled_template is not None}, regex={'regex' if _GPT4O_REGEX else 'pure-python'}",
    )
    check(
        "Special tokens & EOS ID",
        tok.eos_token_id == 200006
        and tok.special_tokens.get("<|message_user|>") == 200000
        and tok.special_tokens.get("<|message_model|>") == 200001
        and tok.special_tokens.get("<|message_system|>") == 200002
        and tok.special_tokens.get("<|content_text|>") == 200004
        and tok.special_tokens.get("<|content_model_end_sampling|>") == 200006
        and tok.special_tokens.get("<|content_thinking|>") == 200008
        and tok.special_tokens.get("<|end_message|>") == 200010
        and tok.special_tokens.get("<|content_invoke_tool_json|>") == 200049,
        f"eos={tok.eos_token_id}, specials={len(tok.special_tokens)}",
    )

    samples = [
        "Hello, Pascal GP102 & GP104!",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "Don't stop believing! 1234567890 — café naïve 日本語 🚀⚡",
        "<|message_user|><|content_text|>2 + 2 = ?<|end_message|>",
    ]
    all_rt = True
    rt_info: List[str] = []
    for s in samples:
        ids = tok.encode(s, parse_special=True)
        dec = tok.decode(ids, skip_special=False)
        if dec != s:
            all_rt = False
            rt_info.append(f"mismatch: {s!r} -> {dec!r}")
        else:
            rt_info.append(f"{len(ids)}tok")
    check("Encode/Decode exact round-trip (ASCII, code, Unicode, specials)", all_rt, ", ".join(rt_info))

    # Verify all 7 Inkling-2 reasoning_effort levels
    effort_ok = True
    for eff_key, eff_num in EFFORT_MAP.items():
        rendered = tok.render_chat(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is 6 * 7?"},
            ],
            reasoning_effort=eff_key,
        )
        expected_val = "0" if eff_num == 0.0 else str(eff_num)
        want = f"<|message_system|><|content_text|>Thinking effort level: {expected_val}<|end_message|>"
        fallback = _render_inkling2_fallback(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is 6 * 7?"},
            ],
            reasoning_effort=eff_key,
        )
        if want not in rendered or rendered != fallback:
            effort_ok = False
            print(f"  effort mismatch for {eff_key}: jinja={rendered!r} fallback={fallback!r}")
    check("All 7 Inkling-2 effort_map levels (jinja2 == stdlib fallback)", effort_ok, ", ".join(EFFORT_MAP.keys()))

    # Verify tool declaration + tool call rendering
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_temp",
                "description": "Read GPU temperature",
                "parameters": {"type": "object", "properties": {"gpu": {"type": "integer"}}},
            },
        }
    ]
    tool_msgs = [
        {"role": "user", "content": "Check GPU 0 temp"},
        {
            "role": "assistant",
            "reasoning_content": "Let's query GPU 0.",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_gpu_temp", "arguments": '{"gpu": 0}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 42}'},
    ]
    t_jinja = tok.render_chat(tool_msgs, reasoning_effort="medium", tools=tools)
    t_fb = _render_inkling2_fallback(tool_msgs, reasoning_effort="medium", tools=tools)
    t_ids = tok.encode(t_jinja, parse_special=True)
    check(
        "Tool declarations & tool-call history template + tokenize",
        t_jinja == t_fb
        and "<|content_xml|>" in t_jinja
        and "<|content_invoke_tool_json|>" in t_jinja
        and "<|message_tool|>get_gpu_temp<|content_text|>" in t_jinja
        and tok.decode(t_ids) == t_jinja,
        f"{len(t_ids)} tokens",
    )

    # Verify streaming InklingStreamParser (thinking + content + tool call + EOS)
    stream_text = (
        "<|message_model|><|content_thinking|>Step 1: 6*7=42 🚀<|end_message|>"
        "<|message_model|><|content_text|>The answer is 42.<|end_message|>"
        '<|message_model|>get_gpu_temp<|content_invoke_tool_json|>{"name":"get_gpu_temp","args":{"gpu":0}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    stream_ids = tok.encode(stream_text, parse_special=True)
    parser = InklingStreamParser(tok)
    got_think, got_text, got_tools, got_stop = [], [], [], False
    for tid in stream_ids:
        for ev in parser.feed_token(tid):
            if ev.kind == "thinking":
                got_think.append(ev.text)
            elif ev.kind == "content":
                got_text.append(ev.text)
            elif ev.kind == "tool_call":
                got_tools.append((ev.tool_name, ev.tool_args))
            elif ev.kind == "stop":
                got_stop = True
    check(
        "InklingStreamParser (thinking + content + tool_call + EOS)",
        "".join(got_think) == "Step 1: 6*7=42 🚀"
        and "".join(got_text) == "The answer is 42."
        and got_tools == [("get_gpu_temp", {"gpu": 0})]
        and got_stop,
        f"think={''.join(got_think)!r}, text={''.join(got_text)!r}, tools={got_tools}",
    )

    # Verify parallel multi-tool calls + trailing-comma JSON recovery
    par_text = (
        '<|message_model|>get_gpu_temp<|content_invoke_tool_json|>{"name":"get_gpu_temp","args":{"gpu":0,}}<|end_message|>'
        '<|message_model|>get_gpu_temp<|content_invoke_tool_json|>{"name":"get_gpu_temp","args":{"gpu":1}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    p2 = InklingStreamParser(tok)
    par_tools = []
    for tid in tok.encode(par_text, parse_special=True):
        for ev in p2.feed_token(tid):
            if ev.kind == "tool_call":
                par_tools.append((ev.tool_name, ev.tool_args))
    check(
        "Parallel multi-tool calls + trailing-comma JSON recovery",
        par_tools == [("get_gpu_temp", {"gpu": 0}), ("get_gpu_temp", {"gpu": 1})],
        f"tools={par_tools}",
    )

    print(f"tokenizer_inkling self-test: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--self-test":
        return run_self_test(sys.argv[2])
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        default_gguf = "models/Inkling-2-Mini/Inkling-2-Mini-P6000-Optimum.gguf"
        return run_self_test(default_gguf)
    print(f"Usage: {sys.argv[0]} --self-test <path/to/Inkling-2-Mini.gguf>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
