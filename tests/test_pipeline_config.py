from __future__ import annotations

import pytest

from funfact.config import load_config_file


def test_pipeline_config_inheritance_deep_merges_overrides(tmp_path) -> None:
    parent = tmp_path / "parent.yaml"
    parent.write_text(
        "pipeline:\n  output_dir: old\nscene_analyzer:\n  qwen:\n    device: cuda\n    retries: 1\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        "extends: parent.yaml\npipeline:\n  output_dir: fresh\nscene_analyzer:\n  qwen:\n    retries: 3\n",
        encoding="utf-8",
    )

    config = load_config_file(child)

    assert config["pipeline"]["output_dir"] == "fresh"
    assert config["scene_analyzer"]["qwen"] == {"device": "cuda", "retries": 3}


def test_pipeline_config_inheritance_rejects_cycles(tmp_path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("extends: second.yaml\n", encoding="utf-8")
    second.write_text("extends: first.yaml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Cyclic pipeline config inheritance"):
        load_config_file(first)
