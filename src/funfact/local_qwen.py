from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from typing import TypeVar

import torch
from pydantic import BaseModel, ValidationError
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

logger = logging.getLogger(__name__)

StructuredResponse = TypeVar("StructuredResponse", bound=BaseModel)


def _extract_json_object(text: str) -> dict:
    """Extract the first complete JSON object from a model response."""
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"Qwen did not return a JSON object: {text[:500]}")


class LocalQwen:
    """Shared local Qwen2.5-VL model for image and text structured generation."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str,
        torch_dtype: str,
        min_pixels: int,
        max_pixels: int,
        max_new_tokens: int,
        retries: int,
    ):
        if not torch.cuda.is_available() and device.startswith("cuda"):
            raise RuntimeError("Local Qwen is configured for CUDA, but torch.cuda.is_available() is false")

        dtype = {
            "auto": "auto",
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(torch_dtype)
        if dtype is None:
            raise ValueError(f"Unsupported Qwen torch_dtype: {torch_dtype}")

        logger.info("Loading local Qwen model %s", model_name_or_path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            device_map="auto" if device.startswith("cuda") else device,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        self.model.eval()
        # The bundled checkpoint stores a sampling temperature even though
        # all benchmark calls below use deterministic greedy decoding. Recent
        # Transformers versions warn on every ``generate`` call for that
        # ignored value, which can flood multi-scene logs without changing a
        # single token. Clear only the inactive sampling parameter.
        self.model.generation_config.temperature = None
        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.input_device = next(self.model.parameters()).device
        self.max_new_tokens = max_new_tokens
        self.retries = retries
        logger.info("Local Qwen loaded on %s", self.input_device)

    @torch.inference_mode()
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredResponse],
        image: str | None = None,
    ) -> StructuredResponse:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        correction = ""
        last_error: Exception | None = None

        for attempt in range(self.retries + 1):
            strict_prompt = (
                f"{user_prompt}\n\n"
                "Return only one valid JSON object. Do not use Markdown or add explanations.\n"
                f"The JSON must match this schema exactly:\n{schema}{correction}"
            )
            user_content: list[dict[str, str]] = []
            if image is not None:
                user_content.append({"type": "image", "image": image})
            user_content.append({"type": "text", "text": strict_prompt})
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]

            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.input_device)

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
            output = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            try:
                return response_model.model_validate(_extract_json_object(output))
            except (ValueError, ValidationError) as error:
                last_error = error
                logger.warning("Invalid Qwen structured response (attempt %d): %s", attempt + 1, error)
                correction = (
                    "\n\nYour previous response was invalid. Correct the following validation problem and "
                    f"return a fresh JSON object:\n{error}"
                )

        raise RuntimeError(f"Qwen failed to produce {response_model.__name__}: {last_error}")


@lru_cache(maxsize=2)
def get_local_qwen(
    model_name_or_path: str,
    device: str = "cuda",
    torch_dtype: str = "bfloat16",
    min_pixels: int = 200704,
    max_pixels: int = 1003520,
    max_new_tokens: int = 2048,
    retries: int = 1,
) -> LocalQwen:
    """Return a process-wide shared model so VLM and relation inference reuse VRAM."""
    return LocalQwen(
        model_name_or_path=model_name_or_path,
        device=device,
        torch_dtype=torch_dtype,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_new_tokens=max_new_tokens,
        retries=retries,
    )
