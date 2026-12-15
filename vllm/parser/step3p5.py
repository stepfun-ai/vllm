# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-3.5 / Step-3.7 parser for tool calls and reasoning.

Both models use the Qwen3 XML tool-call grammar with tokenizer-specific
reasoning and tool-call delimiters. Two other things differ from `Qwen3Parser`:

* The chat template always prefills `<think>\\n` and has no switch to turn
  thinking off, so `enable_thinking` is ignored.
* The model closes reasoning with `\\n</think>\\n`, so trailing reasoning
  whitespace is stripped.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.parser.engine.parser_engine_config import ParserEngineConfig
from vllm.parser.qwen3 import CHATML_TURN_BOUNDARIES, Qwen3Parser, qwen3_config
from vllm.tokenizers.step_special_tokens import get_step_token_suffix

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


@functools.cache
def step3p5_config(suffix: str = "") -> ParserEngineConfig:
    return replace(
        qwen3_config(
            thinking=True,
            name="step3p5",
            think_start=f"<think{suffix}>",
            think_end=f"</think{suffix}>",
            tool_start=f"<tool_call{suffix}>",
            tool_end=f"</tool_call{suffix}>",
            turn_boundary_tokens=frozenset(
                f"{token[:-1]}{suffix}>" for token in CHATML_TURN_BOUNDARIES
            ),
        ),
        strip_trailing_reasoning_whitespace=True,
    )


class Step3p5Parser(Qwen3Parser):
    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        if "parser_engine_config" not in kwargs:
            kwargs["parser_engine_config"] = step3p5_config(
                get_step_token_suffix(tokenizer)
            )
        super().__init__(tokenizer, tools, **kwargs)
        self.thinking_enabled = True
