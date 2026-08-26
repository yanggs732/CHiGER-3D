import json
import os
from collections.abc import Mapping
from typing import Any

from openai import OpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)

from .vlm_agent import SceneAnalysis, VLMAgent


class GPTAgent(VLMAgent):
    """VLM agent backed by GPT."""

    def __init__(
        self,
        config: Mapping[str, Any],
        log_dir: str | None = None,
        load_response_cache_log_dir: str | None = None,
    ):
        super().__init__(config=config, log_dir=log_dir, load_response_cache_log_dir=load_response_cache_log_dir)
        self.model = self.config["gpt_agent"]["model"]
        self.client = OpenAI()

    def cache_step_request_response(self, step_idx: int, request_data: Mapping, response_data: Mapping) -> None:
        if self.step_response_log_dir is None:
            return

        user_messages = "\n".join(
            content.get("text", "")
            for content in request_data.get("content", [])
            if isinstance(content, dict) and content.get("type") == "text"
        )

        step_data = {
            "step": step_idx,
            "request": {
                "system_prompt": self.system_prompt if step_idx == 0 else None,
                "user_messages": user_messages,
                "has_image": any(
                    content.get("type") == "image_url"
                    for content in request_data.get("content", [])
                    if isinstance(content, dict)
                ),
            },
            "response": response_data,
        }

        cache_path = os.path.join(self.step_response_log_dir, f"step_{step_idx:d}.json")
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(step_data, f, indent=2, ensure_ascii=False)

    def _call_api(self, base64_image: str, step_idx: int) -> SceneAnalysis:
        developer_msg: ChatCompletionDeveloperMessageParam = {
            "role": "developer",
            "content": self.system_prompt,
        }
        user_msg: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": "high",
                    },
                },
            ],
        }
        messages: list[ChatCompletionMessageParam] = [developer_msg, user_msg]

        response: ChatCompletion = self.client.beta.chat.completions.parse(
            model=self.model,
            response_format=SceneAnalysis,
            messages=messages,
        )

        self.cache_step_request_response(step_idx, user_msg, response.model_dump(warnings=False))
        return response.choices[0].message.parsed

    def _load_from_cache(self, step_idx: int) -> SceneAnalysis:
        if step_idx not in self.step_idx_to_response_cache_path:
            raise ValueError(f"No cached response found for step {step_idx}")

        with open(self.step_idx_to_response_cache_path[step_idx], encoding="utf-8") as f:
            cached_data = json.load(f)

        response_data = cached_data["response"]
        self.cache_step_request_response(step_idx, {}, response_data)  # Write the loaded cache to the new log folder
        return SceneAnalysis.model_validate(response_data["choices"][0]["message"]["parsed"])
