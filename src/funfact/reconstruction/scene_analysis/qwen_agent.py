import json
import os
from collections.abc import Mapping
from typing import Any

from ...local_qwen import get_local_qwen
from .vlm_agent import SceneAnalysis, VLMAgent


class QwenAgent(VLMAgent):
    """VLM agent backed by a local Qwen2.5-VL model."""

    def __init__(
        self,
        config: Mapping[str, Any],
        log_dir: str | None = None,
        load_response_cache_log_dir: str | None = None,
    ):
        super().__init__(config=config, log_dir=log_dir, load_response_cache_log_dir=load_response_cache_log_dir)
        # Do not reserve the 7B model's GPU memory when every requested frame
        # is already covered by the response cache.  A cache-backed export
        # still uses the exact same parsed Qwen responses; the generator is
        # materialized only if an uncached frame actually needs inference.
        self._qwen_config = dict(self.config["qwen"])
        self.generator = None

    def _cache_response(self, step_idx: int, response: SceneAnalysis) -> None:
        if self.step_response_log_dir is None:
            return
        step_data = {
            "step": step_idx,
            "backend": "local_qwen",
            "response": response.model_dump(),
        }
        cache_path = os.path.join(self.step_response_log_dir, f"step_{step_idx:d}.json")
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(step_data, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _deduplicate_objects(response: SceneAnalysis) -> SceneAnalysis:
        """Remove repeated VLM entries for the same category and image region.

        Vision-language models occasionally emit the same object several times
        when asked for exhaustive coverage.  Keeping those entries consumes the
        one-to-one detector association slots and creates duplicate map tracks.
        Distinct instances of the same category are retained when their boxes
        do not almost completely overlap.
        """

        def normalized_name(name: str) -> str:
            return " ".join(name.lower().replace("_", " ").replace("-", " ").split())

        def box_iou(box_a: list[float], box_b: list[float]) -> float:
            if len(box_a) != 4 or len(box_b) != 4:
                return 0.0
            ax1, ay1, ax2, ay2 = box_a
            bx1, by1, bx2, by2 = box_b
            inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
            inter = inter_w * inter_h
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            return inter / union if union > 0.0 else 0.0

        kept = []
        for obj in response.objects:
            name = normalized_name(obj.name)
            duplicate = any(
                name == normalized_name(previous.name)
                and box_iou(obj.bounding_box, previous.bounding_box) >= 0.9
                for previous in kept
            )
            if not duplicate:
                kept.append(obj)
        response.objects = kept
        return response

    @classmethod
    def _normalize_response(cls, response: SceneAnalysis) -> SceneAnalysis:
        # Qwen2.5-VL commonly localizes objects on a 0-1000 coordinate grid
        # even when the prompt asks for normalized coordinates.
        for obj in response.objects:
            obj.name = " ".join(obj.name.replace("_", " ").split())
            if len(obj.bounding_box) != 4:
                continue
            if max(obj.bounding_box) > 1.0:
                obj.bounding_box = [coordinate / 1000.0 for coordinate in obj.bounding_box]
            obj.bounding_box = [min(1.0, max(0.0, coordinate)) for coordinate in obj.bounding_box]
        return cls._deduplicate_objects(response)

    def _call_api(self, base64_image: str, step_idx: int) -> SceneAnalysis:
        if self.generator is None:
            self.generator = get_local_qwen(**self._qwen_config)
        response = self.generator.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=(
                "Analyze this indoor scene image exhaustively and list every visible physical object instance. "
                "Scan the image systematically from left to right and from foreground to background. Include "
                "room structure, furniture, appliances, containers and their visible contents, food items, "
                "dishes, utensils, books, electronics, toiletries, decorations, and other small movable props, "
                "plus interactive parts such as handles, knobs, buttons, switches, burners, and faucets. "
                "Keep repeated category instances separate, retain partially visible objects when they can be "
                "grounded, and return one tight normalized bounding box per physical instance."
            ),
            response_model=SceneAnalysis,
            image=f"data:image/jpeg;base64,{base64_image}",
        )
        response = self._normalize_response(response)
        self._cache_response(step_idx, response)
        return response

    def _load_from_cache(self, step_idx: int) -> SceneAnalysis:
        if step_idx not in self.step_idx_to_response_cache_path:
            raise ValueError(f"No cached response found for step {step_idx}")

        with open(self.step_idx_to_response_cache_path[step_idx], encoding="utf-8") as f:
            cached_data = json.load(f)

        response_data = cached_data["response"]
        if "choices" in response_data:
            response = SceneAnalysis.model_validate(response_data["choices"][0]["message"]["parsed"])
        else:
            response = SceneAnalysis.model_validate(response_data)
        response = self._normalize_response(response)
        self._cache_response(step_idx, response)
        return response
