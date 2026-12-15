# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike


@lru_cache
def get_step_token_suffix(tokenizer: TokenizerLike) -> str:
    """Return the shared Step boundary suffix (including '_'), or '' for legacy."""
    vocab = tokenizer.get_vocab()
    stems = ("<think", "</think", "<tool_call", "</tool_call")
    suffixes = {
        token[len(stem) : -1]
        for token in vocab
        for stem in stems
        if token.startswith(stem + "_") and token.endswith(">")
    }
    if not suffixes:
        return ""
    if len(suffixes) != 1:
        raise ValueError(f"Conflicting Step special-token suffixes: {sorted(suffixes)}")
    (suffix,) = suffixes
    missing = [f"{stem}{suffix}>" for stem in stems if f"{stem}{suffix}>" not in vocab]
    if missing:
        raise ValueError(f"Missing hash-safe Step boundary tokens: {missing}")
    return suffix
