from types import SimpleNamespace

from funfact.reconstruction.detection.item_detector import (
    select_functional_part_queries,
)


def _object(name: str, parts: list[str]):
    return SimpleNamespace(name=name, functional_parts=parts)


def test_parent_conditioned_queries_work_when_vlm_omits_parts():
    result = select_functional_part_queries(
        _object("microwave", []),
        {"microwave": ["button", "keypad", "handle"]},
    )

    assert result == ["button", "keypad", "handle"]


def test_parent_conditioned_queries_do_not_scan_unrelated_objects():
    result = select_functional_part_queries(
        _object("apple", []),
        {"microwave": ["button", "keypad"]},
    )

    assert result == []


def test_vlm_and_parent_queries_are_normalised_and_deduplicated():
    result = select_functional_part_queries(
        _object("Coffee_Machine", ["Power-Button"]),
        {
            "coffee machine": ["power button", "brew_button"],
            "power button": ["indicator"],
        },
    )

    assert result == ["power button", "brew button", "indicator"]


def test_unconditioned_vocabulary_still_requires_a_vlm_part_proposal():
    assert select_functional_part_queries(_object("microwave", []), ["button"]) == []
    assert select_functional_part_queries(
        _object("microwave", ["handle"]), ["button"]
    ) == ["handle", "button"]
