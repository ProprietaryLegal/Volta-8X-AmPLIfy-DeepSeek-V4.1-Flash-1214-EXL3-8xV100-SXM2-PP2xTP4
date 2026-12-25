# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 text tokenizer using the checkpoint's independent prompt encoding."""

import copy

from transformers import PreTrainedTokenizerFast

from vllm import envs
from vllm.third_party.deepseek_v41 import encoding_1214
from vllm.third_party.deepseek_v41.encoding import encode_messages

from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# VLLM_V41_ENCODING_1214 (default off): DeepSeek-V4.1-Flash-1214's prompt tokenization. The rendered text is the
# same as 1017's; the 1214 reference encoder (third_party/deepseek_v41/encoding_1214.py) returns it as a str
# subclass, Prompt1214, that carries the character spans of the control tokens the TEMPLATE wrote. Only those
# spans become control ids; the same spellings inside user text, system text or tool results are encoded as plain
# text, and the eight grounding markers stay control tokens only inside assistant content. A Prompt1214 that is
# sliced, joined or lower-cased by other code becomes a plain str and loses its spans: every path from a chat to
# ids therefore keeps the object whole until it is encoded here, and a path that cannot carry the spans raises
# (the batched __call__ below) rather than encoding the text the 1017 way. Read once at import.
ENCODING_1214 = envs.VLLM_V41_ENCODING_1214
Prompt1214 = encoding_1214._Prompt

_ENCODE_DEFAULTS = {"text_pair": None, "padding": False, "stride": 0, "return_tensors": None}


def encode_1214_with_marks(prompt, tokenizer):
    """(ids, marks) of an intact 1214 prompt: the ids of encoding_1214.tokenize_prompt (same loop, same literal
    tokenizer) and, for each special span in order, the index of its control id in ids. The prefix token cache
    cuts at these marks. Raises on spans out of order (the reference would not encode them meaningfully)."""
    if not isinstance(prompt, Prompt1214):
        raise TypeError("encode_1214_with_marks needs the intact prompt from the 1214 encoder")
    backend = tokenizer.backend_tokenizer
    plain, special_ids = encoding_1214._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    ids: list[int] = []
    marks: list[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start < cursor or end <= start:
            raise ValueError(f"VLLM_V41_ENCODING_1214: special span ({start}, {end}) out of order at {cursor}")
        if start > cursor:
            ids.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        marks.append(len(ids))
        ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
    return ids, marks


def _text_only(value):
    if isinstance(value, list):
        for block in value:
            if block.get("type") not in ("text", "tool_result"):
                raise ValueError("V4.1 first profile admits text and tool results only")
            _text_only(block.get("content", block.get("text")))
    elif isinstance(value, str) and (
        "<｜deepseek_image｜>" in value or "<image>" in value
    ):
        raise ValueError("V4.1 first profile does not admit image inputs")


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    wrapped = copy.copy(tokenizer)
    added_vocab, size = tokenizer.get_added_vocab(), len(tokenizer)

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(self, messages, tools=None, **kwargs):
            conversation = copy.deepcopy(kwargs.get("conversation", messages))
            for message in conversation:
                _text_only(message.get("content"))
                _text_only(message.get("content_blocks"))
            if tools:
                conversation.insert(0, {"role": "system", "tools": tools})
            thinking = kwargs.get("thinking", False) or kwargs.get(
                "enable_thinking", False
            )
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking, effort = False, None
            elif effort == "medium":
                effort = 75
            elif effort == "xhigh":
                effort = 100
            prompt = (encoding_1214.encode_messages if ENCODING_1214 else encode_messages)(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
            )
            if not kwargs.get("tokenize", True):
                return prompt
            options = {
                k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
            }
            return self.encode(prompt, add_special_tokens=False, **options)

        def num_special_tokens_to_add(self):
            return len(self.encode(""))

        def __len__(self):
            return size

        def get_added_vocab(self):
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    if not ENCODING_1214:
        wrapped.__class__ = _DeepseekV41Tokenizer
        return wrapped

    class _DeepseekV41Tokenizer1214(_DeepseekV41Tokenizer):
        def encode(self, text, *args, **kwargs):
            if not isinstance(text, Prompt1214):
                return super().encode(text, *args, **kwargs)
            return self._encode_1214(text, *args, **kwargs)

        def _encode_1214(self, text, add_special_tokens=True, truncation=None, max_length=None, **kwargs):
            # Only the arguments the server passes can be honoured exactly; anything else cannot carry the spans.
            extra = {k: v for k, v in kwargs.items() if _ENCODE_DEFAULTS.get(k, object()) != v}
            if extra:
                raise TypeError(f"VLLM_V41_ENCODING_1214: encode of a 1214 prompt cannot honour {sorted(extra)}")
            if add_special_tokens and super().encode("", add_special_tokens=True):
                raise TypeError("VLLM_V41_ENCODING_1214: this tokenizer adds special tokens; a 1214 prompt is "
                                "encoded with add_special_tokens=False")
            ids = encoding_1214.tokenize_prompt(text, self)
            if truncation not in (None, False, "do_not_truncate"):
                limit = max_length if max_length is not None else self.model_max_length
                if len(ids) > limit:
                    ids = ids[:limit] if self.truncation_side == "right" else ids[len(ids) - limit:]
            return ids

        def __call__(self, text=None, *args, **kwargs):
            items = text if isinstance(text, (list, tuple)) else [text]
            if any(isinstance(t, Prompt1214) for t in items):
                raise TypeError("VLLM_V41_ENCODING_1214: a 1214 prompt cannot go through the batched tokenizer "
                                "call (it would lose its control-token spans); encode it with encode()")
            return super().__call__(text, *args, **kwargs)

    _DeepseekV41Tokenizer1214.__name__ = f"DSV41E1214{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer1214
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
