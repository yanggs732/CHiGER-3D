import base64
import io
import logging
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from importlib.resources import files as _pkg_files
from typing import Any

import numpy as np
from jinja2 import Environment, FileSystemLoader
from PIL import Image
from pydantic import BaseModel, Field

_PKG_DIR = _pkg_files(__package__)  # type: ignore
logger = logging.getLogger(__name__)


class SceneObject(BaseModel):
    name: str = Field(
        ...,
        description="Name of the object. "
        "It should be a common name that can be used to refer to the object in the scene, like 'stove', 'light switch', etc. "
        "Avoid using 'and' or 'or' in the name.",
    )
    description: str = Field(
        ...,
        description="Description of the object. "
        "It could be a spatial description of the object, like 'a cabinet above a sink', or a feature description of the object, "
        "like 'dual switch light switch', or both. "
        "The description should be specific enough to identify the object in the scene.",
    )
    functional_parts: list[str] = Field(
        default_factory=list,
        description=(
            "List of functional parts of the object."
            " The functional parts should be specific enough to identify the part in the scene, "
            "for example, a 'stove' object may have functional parts like 'burner', 'knob'"
            "If the object has no functional parts, leave it empty. "
            "If the object has multiple functional parts, list them separately. "
            "Avoid using 'and' or 'or' in the functional parts. "
        ),
    )
    bounding_box: list[float] = Field(
        ...,
        description=(
            "Bounding box of the object in the format [x_min, y_min, x_max, y_max]. "
            "The coordinates should be normalized to the range [0, 1] relative to the image dimensions."
            "The origin (0, 0) is at the top-left corner of the image, x increases to the right, and y increases downwards."
            "The bounding box should be tight around the object, not including any background."
        ),
    )


class SceneAnalysis(BaseModel):
    objects: list[SceneObject] = Field(
        default_factory=list,
        description="List of identified objects in the current image.",
    )


class VLMAgent(ABC):
    def __init__(
        self,
        config: Mapping[str, Any],
        log_dir: str | None = None,
        load_response_cache_log_dir: str | None = None,
    ):
        self.config = config
        self.system_prompt = (_PKG_DIR / "prompts" / "scene_analysis_system_prompt.md").read_text(encoding="utf-8")

        self.step_response_log_dir = None
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)
            self.step_response_log_dir = os.path.join(log_dir, "api_requests_response_step")
            os.makedirs(self.step_response_log_dir, exist_ok=True)

        self._is_initial_log = True

        self.step_idx_to_response_cache_path: dict[int, str] = {}
        if load_response_cache_log_dir is not None:
            self.load_response_from_log_dir(load_response_cache_log_dir)

        self.template_env = Environment(
            loader=FileSystemLoader(str(_PKG_DIR / "templates")), trim_blocks=True, lstrip_blocks=True
        )
        self.markdown_template = self.template_env.get_template("scene_analysis_log.md")

    def load_response_from_log_dir(self, load_response_cache_log_dir: str) -> None:
        logger.info(f"Loading cached VLM responses from {load_response_cache_log_dir}")

        self.step_idx_to_response_cache_path.clear()
        response_log_dir = os.path.join(load_response_cache_log_dir, "api_requests_response_step")
        if not os.path.exists(response_log_dir):
            raise ValueError(f"Response log directory {response_log_dir} does not exist")
        for filename in os.listdir(response_log_dir):
            match = re.match(r"step_(\d+)\.json", filename)
            if match:
                step_idx = int(match.group(1))
                self.step_idx_to_response_cache_path[step_idx] = os.path.join(response_log_dir, filename)

    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def encode_numpy_image(self, image_rgb: np.ndarray) -> str:
        buffer = io.BytesIO()
        Image.fromarray(image_rgb, mode="RGB").save(buffer, format="JPEG")
        buffer.seek(0)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _encode_input(self, image_input: str | np.ndarray) -> str:
        if isinstance(image_input, str):
            return self.encode_image(image_input)
        elif isinstance(image_input, np.ndarray):
            return self.encode_numpy_image(image_input)
        raise ValueError("image_input must be a file path (str) or numpy array")

    def log_scene_analysis(self, step_idx: int, analysis: SceneAnalysis) -> None:
        formatted_log = self.markdown_template.render(
            step=step_idx,
            objects=analysis.objects,
        )
        logger.info(formatted_log)

    def analyze_image(self, image_input: str | np.ndarray, step_idx: int = 0) -> SceneAnalysis:
        if step_idx in self.step_idx_to_response_cache_path:
            scene_analysis = self._load_from_cache(step_idx)
        else:
            if self.step_idx_to_response_cache_path:
                logger.warning("No cached response for step %d, proceeding with API call.", step_idx)
            scene_analysis = self._call_api(self._encode_input(image_input), step_idx)

        self.log_scene_analysis(step_idx, scene_analysis)
        return scene_analysis

    @abstractmethod
    def _call_api(self, base64_image: str, step_idx: int) -> SceneAnalysis: ...

    @abstractmethod
    def _load_from_cache(self, step_idx: int) -> SceneAnalysis: ...
