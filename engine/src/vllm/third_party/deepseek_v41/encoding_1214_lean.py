# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_FRONT_LEAN: encoding_1214.encode_messages with one copy of the chat instead of dozens.

encoding_1214.py is the checkpoint's own encoder, kept byte for byte. A long chat is slow in it for three reasons that
have nothing to do with the format: it copies the message tree three times (copy.deepcopy), it builds the prompt with
``prompt += message`` (the whole text once more for every message) and it searches the last user message once per
message. This file renders the same messages with the same helpers and templates into a list of pieces and joins them
once. THE RULE: the text and special_spans equal the reference's for every input, and an input the reference refuses is
refused (tests/renderers/test_v41_front_lean.py compares the two). Text only: media data is never asked for here.
"""

import copy
from typing import Any, Dict, List, Optional, Union

from . import encoding_1214 as ref

_Prompt, _special, _format, _join = ref._Prompt, ref._special, ref._format_prompt, ref._join_prompts
_PLAIN = (str, int, float, bool, type(None))
_RESULT_HEAD, _RESULT_TAIL = ref.tool_output_template.split("{content}")
assert ref.assistant_msg_template == "{reasoning}{content}{tool_calls}" + ref.eos_token
assert ref.assistant_msg_wo_eos_template == "{reasoning}{content}{tool_calls}"
assert ref.thinking_template == "{reasoning_content}" and ref.system_msg_template == "{content}"
assert "{" not in _RESULT_HEAD + _RESULT_TAIL and "}" not in _RESULT_HEAD + _RESULT_TAIL


def _fresh(value: Any) -> Any:
    """copy.deepcopy and _strip_input_spans of request data in one pass; the immutable leaves are shared."""
    kind = type(value)
    if kind in _PLAIN:
        return value
    if kind is dict:
        return {key: _fresh(item) for key, item in value.items()}
    if kind is list:
        return [_fresh(item) for item in value]
    return ref._strip_input_spans(copy.deepcopy(value))


def _merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """encoding_1214.merge_tool_messages over _fresh copies."""
    merged: List[Dict[str, Any]] = []
    for message in messages:
        msg = _fresh(message)
        role = msg.get("role")
        last = merged[-1] if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1] else None
        if role == "tool":
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            block = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": content}
            if last is not None:
                last["content_blocks"].append(block)
            else:
                merged.append({"role": "user", "content_blocks": [block]})
        elif role == "user":
            blocks = msg.get("content_blocks")
            if blocks is None:
                content = msg.get("content", "")
                blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            if last is not None and last.get("task") is None:
                last["content_blocks"].extend(blocks)
            else:
                msg["content_blocks"] = blocks
                merged.append(msg)
        else:
            merged.append(msg)
    return merged


def _process_in_place(messages: List[Dict[str, Any]]) -> None:
    """encoding_1214.process_image_messages on messages this module owns (its copy and its second look at fields that
    were validated before the merge are left out)."""
    for msg in messages:
        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")
        if msg.get("content_blocks"):
            msg["content_blocks"], _ = ref._process_image_blocks(msg["content_blocks"])
            if not isinstance(msg.get("content"), str):
                msg["content"] = _join(
                    [b.get("text", "") for b in msg["content_blocks"] if isinstance(b, dict) and b.get("type") == "text"],
                    "\n\n",
                )


def _user_pieces(msg: Dict[str, Any], out: List[str]) -> None:
    out.append(_special(ref.USER_SP_TOKEN))
    blocks = msg.get("content_blocks")
    if not blocks:
        out.append(msg.get("content") or "")
        return
    for number, block in enumerate(blocks):
        if number:
            out.append("\n\n")
        kind = block.get("type")
        if kind == "text":
            out.append(block.get("text", ""))
        elif kind == "tool_result":
            content = block.get("content", "")
            if isinstance(content, list):
                content = _join(
                    [b.get("text", "") if b.get("type") == "text" else f"[Unsupported {b.get('type')}]" for b in content],
                    "\n\n",
                )
            if isinstance(content, str):
                out += (_RESULT_HEAD, content, _RESULT_TAIL)
            else:
                out.append(_format(ref.tool_output_template, content=content))
        else:
            out.append(f"[Unsupported {kind}]")


def _assistant_pieces(
    msg: Dict[str, Any], calls: Optional[List[Dict[str, Any]]], thinks: bool, out: List[str]
) -> None:
    if thinks:
        out.append(ref._assistant_content(msg.get("reasoning_content") or ""))
        out.append(_special(ref.thinking_end_token))
    out.append(ref._assistant_content(msg.get("content") or ""))
    if calls:
        out.append("\n\n")
        out.append(_format(
            ref.tool_calls_template,
            dsml_token=_special(ref.dsml_token),
            tool_calls=_join([
                _format(
                    ref.tool_call_template,
                    dsml_token=_special(ref.dsml_token),
                    tool_call_tag_name=ref.tool_call_tag_name,
                    name=ref._tool_name_for_encoding(call),
                    arguments=ref.encode_arguments_to_dsml(call),
                )
                for call in calls
            ], "\n"),
            tc_block_name=ref.tool_calls_block_name,
        ))
    if not msg.get("wo_eos", False):
        out.append(_special(ref.eos_token))


def _message_pieces(
    index: int, messages: List[Dict[str, Any]], last_user: int, thinking: bool, drop: bool,
    effort: Union[str, int, None], out: List[str],
) -> None:
    """encoding_1214.render_message of messages[index], appended to out piece by piece."""
    msg = messages[index]
    role, task = msg.get("role"), msg.get("task")
    if role not in ("system", "user", "assistant") or task is not None:
        # reminders and internal tasks: short, rare, the reference's own words
        out.append(ref.render_message(index, messages, "thinking" if thinking else "chat", drop, effort))
        return
    # converted for every role, as the reference does, so that a malformed list is refused in every role
    tools = ref.tools_from_openai_format(msg["tools"]) if msg.get("tools") else None
    calls = ref.tool_calls_from_openai_format(msg["tool_calls"]) if msg.get("tool_calls") else None
    if index == 0:
        lead = ref.render_reasoning_effort(0, "thinking" if thinking else "chat", effort)
        if lead or role == "system":
            out.append(_special(ref.SYSTEM_SP_TOKEN))
        out.append(lead)
    if role == "system":
        if index > 0:
            out.append(_special(ref.SYSTEM_SP_TOKEN))
        out.append(_format(ref.system_msg_template, content=msg.get("content") or ""))
        if tools:
            out += ("\n\n", ref.render_tools(tools))
        if msg.get("response_format"):
            out += ("\n\n", ref.response_format_template.format(schema=ref.to_json(msg["response_format"])))
    elif role == "user":
        _user_pieces(msg, out)
    else:
        after_task = index >= 1 and messages[index - 1].get("task") is not None
        _assistant_pieces(msg, calls, thinking and not after_task and (not drop or index > last_user), out)
    if index + 1 < len(messages) and messages[index + 1].get("role") not in ("assistant", "latest_reminder"):
        return
    if role == "user" or (role == "system" and index > 0):
        opens = thinking and (not drop or index >= last_user)
        out.append(_special(ref.ASSISTANT_SP_TOKEN))
        out.append(_special(ref.thinking_start_token if opens else ref.thinking_end_token))


def encode_messages(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: Optional[Union[str, int]] = None,
) -> _Prompt:
    """encoding_1214.encode_messages(messages, thinking_mode, None, drop_thinking, True, reasoning_effort). The
    caller's messages are read, never changed."""
    assert thinking_mode in ("chat", "thinking"), f"Invalid thinking_mode `{thinking_mode}`"
    for msg in messages:
        ref._validate_no_image_sp_tokens(msg)
    full = ref.sort_tool_results_by_call_order(_merge_tool_messages(messages))
    _process_in_place(full)
    thinking = thinking_mode == "thinking"
    drop = drop_thinking and not any(m.get("tools") for m in full)
    if thinking and drop:
        full = ref._drop_thinking_messages(full)
    last_user = ref.find_last_user_index(full)
    out: List[str] = [_special(ref.bos_token)]
    for index in range(len(full)):
        _message_pieces(index, full, last_user, thinking, drop, reasoning_effort, out)
    return _join(out)
