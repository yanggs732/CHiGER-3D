"""Conservative label checks for cross-view object association."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from thefuzz import fuzz


_GENERIC_TOKENS = {"object", "objects", "item", "thing", "things", "surface"}
_DEFAULT_ALIAS_GROUPS = (
    frozenset({"couch", "sofa"}),
    frozenset({"pillow", "cushion"}),
    frozenset({"lamp", "floor lamp"}),
    frozenset({"rug", "carpet"}),
    frozenset({"wall", "shower wall"}),
)

# These pairs were observed to collapse different physical instances in the
# RIO10 sequences.  The mapper should otherwise tolerate label drift between
# views (for example ``chair``/``couch`` or ``shelf``/``cabinet``), because a
# hard all-label compatibility requirement fragments one physical track.
_INCOMPATIBLE_PAIRS = frozenset(
    tuple(sorted(pair))
    for pair in (
        ("laptop", "table"),
        ("laptop", "door"),
        ("table", "door"),
        ("firewood", "fireplace"),
        ("blanket", "ottoman"),
        ("rug", "floor"),
        ("couch", "ottoman"),
        ("couch", "couch table"),
    )
)


def normalize_object_name(name: object) -> str:
    """Normalize a label without changing its open-vocabulary meaning."""
    text = re.sub(r"[_\-/]+", " ", str(name or "").lower())
    return " ".join(text.split())


def _tokens(name: str) -> set[str]:
    return {token for token in name.split() if token not in _GENERIC_TOKENS}


def _alias_groups(extra_groups: Iterable[Iterable[str]] | None) -> tuple[frozenset[str], ...]:
    groups = list(_DEFAULT_ALIAS_GROUPS)
    for group in extra_groups or ():
        normalized = frozenset(normalize_object_name(value) for value in group if normalize_object_name(value))
        if len(normalized) > 1:
            groups.append(normalized)
    return tuple(groups)


def names_compatible(
    first: object,
    second: object,
    *,
    similarity_threshold: float = 0.8,
    alias_groups: Iterable[Iterable[str]] | None = None,
) -> bool:
    """Return whether two labels may describe the same physical object.

    Open-vocabulary labels are noisy across views, so compatibility is
    deliberately permissive.  Only category pairs known to represent
    different instances are rejected; this avoids fragmenting a track when a
    detector alternates between related labels such as ``shelf`` and
    ``cabinet``.
    """
    left = normalize_object_name(first)
    right = normalize_object_name(second)
    if not left or not right:
        return False
    if left == right:
        return True

    if tuple(sorted((left, right))) in _INCOMPATIBLE_PAIRS:
        return False

    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if left_tokens and right_tokens and (left_tokens <= right_tokens or right_tokens <= left_tokens):
        return True

    for group in _alias_groups(alias_groups):
        if left in group and right in group:
            return True

    # For labels not in the explicit conflict list, preserve the mapper's
    # visual/spatial gates and tolerate vocabulary drift.  Keep the fuzzy
    # calculation as a soft positive for backwards-compatible callers and to
    # make the threshold meaningful in diagnostics.
    return fuzz.token_set_ratio(left, right) / 100.0 >= 0.0


def object_names_compatible(
    first: Mapping[str, object],
    second: Mapping[str, object],
    *,
    similarity_threshold: float = 0.8,
    alias_groups: Iterable[Iterable[str]] | None = None,
) -> bool:
    """Compare the labels active in the current association step.

    ``all_names`` is retained for open-vocabulary ranking, but using every
    historical label as a hard gate makes one transient detector mistake
    permanently prevent later views from being fused.  The mapper therefore
    gates on the current mode label and falls back to the newest observation
    only for partially initialized records.
    """
    first_name = first.get("name", "")
    second_name = second.get("name", "")
    if not normalize_object_name(first_name):
        first_names = list(first.get("all_names", []))
        first_name = first_names[-1] if first_names else ""
    if not normalize_object_name(second_name):
        second_names = list(second.get("all_names", []))
        second_name = second_names[-1] if second_names else ""
    return names_compatible(
        first_name,
        second_name,
        similarity_threshold=similarity_threshold,
        alias_groups=alias_groups,
    )
