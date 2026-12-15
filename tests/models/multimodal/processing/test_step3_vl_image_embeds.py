# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Step3-VL image embeddings and prompt expansion."""

from dataclasses import replace

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import TokenizersBackend

from vllm.config import ModelConfig
from vllm.exceptions import PromptUpdateMismatchError
from vllm.model_executor.models.step3_vl import (
    Step3VLDummyInputsBuilder,
    Step3VLForConditionalGeneration,
    Step3VLImageEmbeddingInputs,
    Step3VLMultiModalProcessor,
    Step3VLProcessingInfo,
)
from vllm.multimodal.processing import InputProcessingContext
from vllm.transformers_utils.configs.step3_vl import Step3VLConfig


class _FakeStep3VL:
    @staticmethod
    def _process_image_features(image_features: torch.Tensor) -> torch.Tensor:
        return image_features


def test_image_embedding_inputs_construction():
    """Step3VLImageEmbeddingInputs should store embeddings in the data field."""
    image_embeds = torch.randn(2, 16, 64)

    inputs = Step3VLImageEmbeddingInputs(
        type="image_embeds",
        data=image_embeds,
    )

    assert inputs["type"] == "image_embeds"
    assert torch.equal(inputs["data"], image_embeds)
    assert torch.equal(inputs.data, image_embeds)


def test_image_embedding_inputs_validation_rejects_wrong_rank():
    """Validation should reject tensors with wrong rank."""
    with pytest.raises(ValueError, match="rank"):
        Step3VLImageEmbeddingInputs(
            type="image_embeds",
            data=torch.randn(16, 64),
        )


def test_process_image_embeds_does_not_require_pixel_input_fields():
    """The image_embeds branch should not reference patch pixel metadata."""
    image_embeds = torch.randn(2, 4, 8)
    image_input = Step3VLImageEmbeddingInputs(
        type="image_embeds",
        data=image_embeds,
    )

    outputs = Step3VLForConditionalGeneration._process_image_input(
        _FakeStep3VL(),
        image_input,
    )

    assert len(outputs) == 2
    assert torch.equal(outputs[0], image_embeds[0])
    assert torch.equal(outputs[1], image_embeds[1])


def _image_tokenizer(*, split_legacy=True):
    vocab = {
        "[UNK]": 0,
        "<": 1,
        "im_patch": 2,
        ">": 3,
        "<photo>": 4,
        "<im_start>": 5,
        "<im_end>": 6,
        "<bos>": 7,
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = (
        pre_tokenizers.Whitespace()
        if split_legacy
        else pre_tokenizers.WhitespaceSplit()
    )
    backend.decoder = decoders.Fuse()
    backend.add_special_tokens(["<photo>", "<im_start>", "<im_end>"])
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 7)]
    )
    return TokenizersBackend(tokenizer_object=backend)


@pytest.fixture
def info(tmp_path):
    Step3VLConfig(
        architectures=["Step3VLForConditionalGeneration"], image_token_id=4
    ).save_pretrained(tmp_path)
    config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, dtype="float32")
    return Step3VLProcessingInfo(InputProcessingContext(config, _image_tokenizer()))


@pytest.mark.cpu_test
@pytest.mark.parametrize("placeholder", ["<photo>", "<im_patch>"])
def test_configured_image_token_prompt_replacement(info, placeholder):
    tokenizer = info.get_tokenizer()
    processor = Step3VLMultiModalProcessor(info, Step3VLDummyInputsBuilder(info))

    items = info.parse_mm_data({"image": Image.new("RGB", (16, 16))})
    result = processor(
        tokenizer.encode(placeholder, add_special_tokens=False),
        items,
        hf_processor_mm_kwargs={"num_image_feature_size": 2, "image_size": 16},
    )
    assert result["prompt_token_ids"] == [5, 4, 4, 6]
    (image_range,) = result["mm_placeholders"]["image"]
    assert image_range.extract_embeds_range() == [(1, 2)]


@pytest.mark.cpu_test
def test_only_default_processor_is_reused(info):
    default = info.get_hf_processor()
    override = info.get_hf_processor(image_size=16)
    assert override.image_processor.image_size == 16
    assert override is not info.get_hf_processor(image_size=16)
    assert info.get_hf_processor() is default

    tokenizer = _image_tokenizer()
    info.ctx = replace(info.ctx, tokenizer=tokenizer)
    fresh = info.get_hf_processor()
    assert fresh is not default
    assert fresh.tokenizer is tokenizer


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("prompt", "with_image", "expected_ids"),
    [
        ("<im_patch>", False, [7, 1, 2, 3]),
        ("<im_patch><photo>", True, [7, 1, 2, 3, 5, 4, 4, 6]),
        ("<im_patch>", True, [7, 5, 4, 4, 6]),
    ],
)
def test_text_only_and_mixed_image_placeholders(info, prompt, with_image, expected_ids):
    hf = info.get_hf_processor(num_image_feature_size=2, image_size=16)
    image = Image.new("RGB", (16, 16)) if with_image else None
    assert hf(text=prompt, images=image)["input_ids"] == [expected_ids]


@pytest.mark.cpu_test
def test_unknown_token_is_not_an_image_placeholder(info):
    tokenizer = _image_tokenizer(split_legacy=False)
    info.ctx = replace(info.ctx, tokenizer=tokenizer)
    processor = Step3VLMultiModalProcessor(info, Step3VLDummyInputsBuilder(info))
    ids = tokenizer.encode("unrelated", add_special_tokens=False)
    assert ids == tokenizer.encode("<im_patch>", add_special_tokens=False) == [0]
    items = info.parse_mm_data({"image": Image.new("RGB", (16, 16))})
    with pytest.raises(PromptUpdateMismatchError):
        processor(ids, items)
