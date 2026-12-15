# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    Format,
    SequenceFormat,
    TagFormat,
    TriggeredTagsFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.engine.registered_adapters import Step3p5ParserToolAdapter
from vllm.tokenizers.step_special_tokens import get_step_token_suffix
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel


class Step3p5ToolParser(Step3p5ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen_3_coder"

    def get_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        *,
        reasoning: bool = False,
        strict_level: ToolStrictLevel = ToolStrictLevel.AUTO,
    ) -> StructuralTag | None:
        tag = super().get_structural_tag(
            request, reasoning=reasoning, strict_level=strict_level
        )
        if tag is not None and (suffix := get_step_token_suffix(self.model_tokenizer)):
            _suffix_qwen_envelope(tag.format, suffix)
        return tag


def _suffix_qwen_envelope(fmt: Format, suffix: str) -> None:
    # Change only grammar delimiters, never function names or argument schemas.
    def delimiter(text: str) -> str:
        for marker in ("<think>", "</think>", "<tool_call>"):
            if text.startswith(marker):
                return marker[:-1] + suffix + ">" + text[len(marker) :]
        if text.endswith("</tool_call>"):
            return text[:-1] + suffix + ">"
        return text

    if isinstance(fmt, SequenceFormat):
        for element in fmt.elements:
            _suffix_qwen_envelope(element, suffix)
    elif isinstance(fmt, TagFormat):
        assert isinstance(fmt.begin, str) and isinstance(fmt.end, str)
        fmt.begin, fmt.end = delimiter(fmt.begin), delimiter(fmt.end)
        _suffix_qwen_envelope(fmt.content, suffix)
    elif isinstance(fmt, (AnyTextFormat, TriggeredTagsFormat)):
        fmt.excludes = [delimiter(text) for text in fmt.excludes]
        if isinstance(fmt, TriggeredTagsFormat):
            fmt.triggers = [delimiter(text) for text in fmt.triggers]
            for tag in fmt.tags:
                _suffix_qwen_envelope(tag, suffix)
