# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse chat transport while dispatching to the independent V4.1 encoding."""

from vllm.entrypoints import kept_chat
from vllm.tokenizers import deepseek_v41 as _tok
from vllm.tokenizers.deepseek_v41 import _text_only

from .deepseek_v4 import DeepseekV4Renderer


def _check_1214(prompt):
    """VLLM_V41_ENCODING_1214: a rendered chat text must reach tokenization as the intact 1214 prompt."""
    if _tok.ENCODING_1214 and "prompt" in prompt and not isinstance(prompt["prompt"], _tok.Prompt1214):
        raise TypeError("VLLM_V41_ENCODING_1214: the chat render returned text without its control-token spans")
    return prompt


class DeepseekV41Renderer(DeepseekV4Renderer):
    _kept = kept_chat.KEPT if kept_chat.ON else None

    @classmethod
    def _validate_messages(cls, messages):
        for message in messages:
            if cls._kept is not None and cls._kept.made(message) is not None:
                continue  # it has passed here and was parsed
            _text_only(message.get("content"))
            _text_only(message.get("content_blocks"))

    def render_messages(self, messages, params):
        self._validate_messages(messages)
        conversation, prompt = super().render_messages(messages, params)
        return conversation, _check_1214(prompt)

    async def render_messages_async(self, messages, params):
        self._validate_messages(messages)
        conversation, prompt = await super().render_messages_async(messages, params)
        return conversation, _check_1214(prompt)

    @staticmethod
    def _check_pre_tokenization(prompt, params):
        # apply_pre_tokenization may lower-case the text (an encoder-config option), which makes a plain str and
        # drops the spans: refuse rather than encode a 1214 chat the 1017 way.
        if _tok.ENCODING_1214 and isinstance(prompt.get("prompt"), _tok.Prompt1214) and params.do_lower_case:
            raise TypeError("VLLM_V41_ENCODING_1214: do_lower_case would drop the control-token spans")

    def _tokenize_singleton_prompt(self, prompt, params):
        self._check_pre_tokenization(prompt, params)
        return super()._tokenize_singleton_prompt(prompt, params)

    async def _tokenize_singleton_prompt_async(self, prompt, params):
        self._check_pre_tokenization(prompt, params)
        return await super()._tokenize_singleton_prompt_async(prompt, params)
