"""Optional zero-shot relation inference through local Qwen or OpenAI-compatible APIs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from .candidate_pairing import CandidatePair
from .config import LLMConfig
from .geometry_description import compact_json
from .types import RelationEvidence, normalize_relation

logger = logging.getLogger(__name__)


class RelationProposal(BaseModel):
    relation: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    subject_id: str | None = None
    object_id: str | None = None


class RelationResponse(BaseModel):
    structural_relations: list[RelationProposal] = Field(default_factory=list)
    functional_relations: list[RelationProposal] = Field(default_factory=list)


class RelationBackend(Protocol):
    def generate(self, *, system_prompt: str, user_prompt: str, image: str | None = None) -> Any:
        """Return a RelationResponse or a raw JSON string."""


class DryRunBackend:
    """Backend that never contacts an external model."""

    def generate(self, *, system_prompt: str, user_prompt: str, image: str | None = None) -> RelationResponse:
        return RelationResponse()


class LocalQwenRelationBackend:
    """Adapter around the repository's shared Qwen2.5-VL loader."""

    def __init__(self, config: LLMConfig):
        # Keep Qwen/Transformers imports lazy so geometry-only dry-run works in
        # environments that do not install local VLM dependencies.
        from ..local_qwen import get_local_qwen

        self.config = config
        self.generator = get_local_qwen(
            model_name_or_path=config.model_name_or_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            max_new_tokens=config.max_new_tokens,
            retries=config.retries,
        )

    def generate(self, *, system_prompt: str, user_prompt: str, image: str | None = None) -> RelationResponse:
        response = self.generator.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=RelationResponse,
            image=image,
        )
        return response


class OpenAICompatibleRelationBackend:
    """OpenAI-compatible text/image endpoint with all endpoint details in config/env."""

    def __init__(self, config: LLMConfig):
        from openai import OpenAI

        self.config = config
        api_key = os.environ.get(config.api_key_env)
        kwargs: dict[str, Any] = {"timeout": config.timeout_s}
        if api_key:
            kwargs["api_key"] = api_key
        if config.api_base_url:
            kwargs["base_url"] = config.api_base_url
        self.client = OpenAI(**kwargs)

    def generate(self, *, system_prompt: str, user_prompt: str, image: str | None = None) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": image}})
        response = self.client.chat.completions.create(
            model=self.config.api_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return response.choices[0].message.content or "{}"


SYSTEM_PROMPT = (
    "You are a 3D scene-graph relation reasoner. Structural relations are your responsibility: "
    "decide only part_of, has_part, attached_to, mounted_on, connected_to, support, supported_by, and same_as "
    "from the supplied object "
    "semantics, decoded position encoding, geometric evidence, optional frozen graph-context priors, "
    "and optional images. A graph-context prior is a fallible pretrained-model proposal, not a fact; "
    "verify it against labels, hierarchy, geometry, and images before using it. The deterministic "
    "geometry module is not allowed to decide structural relations in this mode. Use relative position, "
    "distance, contact, projection overlap, containment ratios, object size, labels, and semantic feature "
    "summaries as evidence for your structural decision. Treat deterministic spatial relations as facts, "
    "but never put directional, distance, overlap, containment, contact, near, above, below, "
    "left_of, right_of, in_front_of, or behind into structural_relations. Every proposal is directed and "
    "must be read as subject_id RELATION object_id; never swap the two IDs. supported_by means the subject "
    "is physically resting on or carried by the object, and support is its inverse. For example, chair "
    "supported_by floor is plausible, while floor supported_by chair is not; a floor is normally the "
    "supporting object. part_of means a physical component, integrated/built-in element, or 3DSSG "
    "belonging-to relation, not merely two objects with the same label. attached_to means a direct fixed, "
    "embedded, hinged, hung, or structural connection. mounted_on means fixed installation; connected_to "
    "means a direct physical connection. In the 3DSSG label convention, attached_to also covers broad "
    "architectural connections such as wall-attached-to-floor, ceiling-attached-to-wall, window-attached-to-wall, "
    "door-attached-to-wall, and curtain-hanging-on-wall when contact/overlap/near geometry and the labels "
    "support that interpretation. Do not reduce every such architectural connection to supported_by: "
    "supported_by is reserved for a load-bearing/resting relation. Conversely, do not call an arbitrary "
    "near or overlapping object attached without semantic and geometric structural evidence. The "
    "candidate_pair.allowed_instance_ids list is a hard whitelist: every subject_id and object_id must be "
    "one of those two IDs, and no third scene-context ID may appear in a proposal. Do not describe vague "
    "room/setup membership as part_of; part_of requires a physical component or dataset-style belonging/build-in "
    "relation supported by labels plus containment, contact, or strong overlap evidence (for example, a "
    "built-in cabinet can be part_of a wall). In the 3DSSG vocabulary, same_as means the two distinct instances have "
    "the same semantic object category/type (for example, pillow same_as pillow), and is symmetric; it does "
    "not mean the IDs are literally the same. When both distinct instance labels denote the same semantic "
    "category and there is no stronger contradictory structural evidence, emit same_as explicitly; do not "
    "suppress same_as merely because the two instances are spatially separated. Never use part_of only because "
    "two labels match. Return an empty structural_relations array by default and at "
    "most one structural relation for a pair unless two distinct physical facts are unambiguous. If "
    "evidence is insufficient, return empty relation lists. The relation_direction card is authoritative "
    "for argument order. Output valid JSON only. For every "
    "proposal use exact supplied instance IDs; never create an ID."
)

PROMPT_VERSION = "qwen_structural_relation_reasoning_v15_relags_graph_context"
SEMANTIC_SAME_AS_PROMPT_VERSION = "qwen_semantic_same_as_review_v1"


class RelationLLMRunner:
    """Run, validate, cache, and normalize relation proposals for candidate pairs."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        output_dir: str | Path | None = None,
        backend: RelationBackend | None = None,
    ):
        self.config = config
        # Build the expensive local Qwen/API adapter lazily.  A complete
        # response cache can therefore be inspected or re-ranked after a
        # power/GPU interruption without loading a 7B model first.
        self.backend = backend
        cache_path = Path(config.cache_path)
        if output_dir is not None and not cache_path.is_absolute():
            cache_path = Path(output_dir) / cache_path
        self.cache_path = cache_path
        self.cache: dict[str, dict[str, Any]] = self._load_cache(cache_path)
        self._adjudication_calls = 0
        self._semantic_same_as_calls = 0

    def infer_pairs(
        self,
        pairs: list[CandidatePair],
        payloads: dict[tuple[str, str], dict[str, Any]],
        images: dict[tuple[str, str], str] | None = None,
    ) -> tuple[list[RelationEvidence], list[dict[str, Any]]]:
        images = images or {}
        if self.config.dry_run or isinstance(self.backend, DryRunBackend):
            return [], [
                {
                    "pair": pair.to_dict(),
                    "status": "dry_run",
                    "request_payload": payloads.get(pair.key),
                    "image_available": pair.key in images,
                }
                for pair in pairs
            ]

        relations: list[RelationEvidence] = []
        debug: list[dict[str, Any]] = []
        selected_pairs = pairs[: max(0, self.config.max_pairs)]
        for pair in selected_pairs:
            payload = payloads[pair.key]
            pair_relations, record = self._infer_one(pair, payload, image=images.get(pair.key))
            relations.extend(pair_relations)
            debug.append(record)
            # Persist after every completed pair.  A local VLM call can be
            # interrupted by a power/GPU reset; keeping the cache only until
            # the whole scene finishes would discard all previous inference
            # and make a restart repeat the expensive calls.
            self._save_cache()
        for pair in pairs[len(selected_pairs) :]:
            debug.append({"pair": pair.to_dict(), "status": "skipped_max_pairs"})
        self._save_cache()
        return relations, debug

    def _infer_one(
        self,
        pair: CandidatePair,
        payload: dict[str, Any],
        *,
        image: str | None = None,
    ) -> tuple[list[RelationEvidence], dict[str, Any]]:
        image_digest = _image_digest(image)
        cache_key = hashlib.sha256(
            compact_json(
                {
                    "prompt_version": PROMPT_VERSION,
                    "model": self.config.model_name_or_path or self.config.api_model,
                    "pair": pair.key,
                    "payload": payload,
                    "image_digest": image_digest,
                }
            ).encode("utf-8")
        ).hexdigest()
        cached = self.cache.get(cache_key)
        primary_relations: list[RelationEvidence] = []
        primary_record: dict[str, Any]
        if cached is not None:
            try:
                response = RelationResponse.model_validate(cached.get("parsed", {}))
                primary_relations = self._to_relations(pair, response)
                primary_record = {
                    "pair": pair.to_dict(),
                    "status": "cache_hit",
                    "cache_key": cache_key,
                    "request_payload": payload,
                    "image_available": image is not None,
                    "image_digest": image_digest,
                    "raw_response": cached.get("raw_response"),
                }
                return self._apply_adjudication(
                    pair, payload, image, primary_relations, primary_record
                )
            except ValidationError:
                logger.warning("Ignoring invalid cached relation response for %s", pair.key)

        user_prompt = (
            "Infer structural and functional relations for this exact candidate pair. Structural "
            "relations must be decided by you using the supplied decoded position encoding and geometry. "
            "The graph_context_prior field, when non-empty, contains frozen GNN candidates that may help "
            "but can be rejected; it is never permission to contradict deterministic geometry. "
            "do not wait for a structural relation from the geometry module. The geometry_relations field "
            "contains spatial evidence. Read every proposal as subject_id RELATION object_id in the exact "
            "order given by candidate_pair; never reverse the two IDs. The relation_direction card gives "
            "the required meanings and both directional support evidence entries. support and supported_by "
            "are allowed structural outputs. A floor/ground is normally the supporting object; do not infer "
            "that a floor rests on furniture merely from overlap. For this 3DSSG label set, distinguish "
            "supported_by (load-bearing/resting) from attached_to (fixed, embedded, hung, or architectural "
            "connection). The canonical evaluation aliases are: standing on/lying on -> supported_by, "
            "hanging on -> attached_to, attached to -> attached_to, belonging to/build in -> part_of. "
            "A wall, ceiling, window, door, curtain, or floor pair with contact/overlap and compatible "
            "structural labels may therefore be attached_to even when it is not a support relation. "
            "The structural_label_hint field is a semantic direction hint, not a prediction: verify it "
            "against the geometry, and if it is supported use its exact expected subject/object IDs. "
            "If the two distinct instances have the same semantic category (for example, pillow/pillow) and "
            "there is no stronger contradictory structural evidence, emit the symmetric same_as relation; "
            "do not omit same_as merely because the instances have different IDs or positions. "
            "Return an empty structural array when "
            "evidence is insufficient; do not enumerate alternatives or generic room/setup membership. Other "
            "directional/spatial relation names in geometry_relations are not output targets. The scene_context field lists other known "
            "instances with decoded positions and semantic candidates. If an image is attached, red marks "
            "the subject mask and blue marks the object mask; use it only as supplementary evidence. Return "
            "an object with structural_relations and functional_relations arrays. Return at most one "
            "structural proposal for this pair unless two independent physical facts are certain. The only allowed IDs "
            "for subject_id/object_id are the two IDs in candidate_pair.allowed_instance_ids; never use a "
            "third node from scene_context. Structural candidates are: "
            + ", ".join(self.config.structural_relations)
            + ". Functional candidates are: "
            + ", ".join(self.config.functional_relations)
            + ". Each proposal must use exact subject_id and object_id from the input.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )
        raw_response: Any = None
        last_error: str | None = None
        parsed: RelationResponse | None = None
        for attempt in range(max(0, self.config.retries) + 1):
            try:
                raw_response = self._get_backend().generate(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image=image,
                )
                parsed = _parse_response(raw_response)
                break
            except Exception as error:  # model/API timeouts must not abort a scene
                last_error = str(error)
                logger.warning("Relation LLM response failed for %s (attempt %d): %s", pair.key, attempt + 1, error)

        if parsed is None:
            self.cache[cache_key] = {
                "parsed": RelationResponse().model_dump(),
                "raw_response": _safe_raw(raw_response),
                "error": last_error or "unknown relation LLM error",
            }
            primary_record = {
                "pair": pair.to_dict(),
                "status": "error_downgraded_to_empty",
                "cache_key": cache_key,
                "request_payload": payload,
                "image_available": image is not None,
                "image_digest": image_digest,
                "error": last_error,
                "raw_response": _safe_raw(raw_response),
            }
        else:
            self.cache[cache_key] = {
                "parsed": parsed.model_dump(),
                "raw_response": _safe_raw(raw_response),
            }
            primary_relations = self._to_relations(pair, parsed)
            primary_record = {
                "pair": pair.to_dict(),
                "status": "model_response",
                "cache_key": cache_key,
                "request_payload": payload,
                "image_available": image is not None,
                "image_digest": image_digest,
                "raw_response": _safe_raw(raw_response),
                "parsed": parsed.model_dump(),
            }
        return self._apply_adjudication(
            pair, payload, image, primary_relations, primary_record
        )

    def _apply_adjudication(
        self,
        pair: CandidatePair,
        payload: dict[str, Any],
        image: str | None,
        primary_relations: list[RelationEvidence],
        primary_record: dict[str, Any],
    ) -> tuple[list[RelationEvidence], dict[str, Any]]:
        """Add a focused Qwen review to a contradicted structural answer.

        The primary answer can contain a second valid fact (most notably a
        wall/floor pair can be both attached and load-bearing).  Dropping it
        when the review confirms another fact loses a real 3DSSG predicate,
        so both model-supported structural proposals are passed to the
        consistency checker for evidence gating and de-duplication.
        """

        adjudicated, record = self._infer_adjudication(pair, payload, image=image, primary_relations=primary_relations)
        if record is not None:
            primary_record["adjudication"] = record
        semantic_relations, semantic_record = self._infer_semantic_same_as(
            pair,
            payload,
            image=image,
            primary_relations=[*primary_relations, *adjudicated],
        )
        if semantic_record is not None:
            primary_record["semantic_same_as_review"] = semantic_record
        return [*primary_relations, *adjudicated, *semantic_relations], primary_record

    def _infer_semantic_same_as(
        self,
        pair: CandidatePair,
        payload: dict[str, Any],
        *,
        image: str | None,
        primary_relations: list[RelationEvidence],
    ) -> tuple[list[RelationEvidence], dict[str, Any] | None]:
        """Ask Qwen whether two high-similarity instances share a category.

        DINO/CLIP-like similarity is used only as a bounded request selector;
        it never creates an edge. Qwen must decide whether the semantic
        evidence supports the dataset's category-level ``same_as`` predicate.
        """

        if not self.config.semantic_same_as_enabled:
            return [], None
        feature = payload.get("semantic_feature_relation", {})
        if not isinstance(feature, dict) or not feature.get("same_feature_type"):
            return [], None
        try:
            cosine = float(feature.get("cosine_similarity"))
        except (TypeError, ValueError):
            return [], None
        if not 0.0 <= cosine <= 1.0 or cosine < self.config.semantic_same_as_min_cosine:
            return [], None
        subject_label = str(payload.get("subject", {}).get("label", "")).strip().lower()
        object_label = str(payload.get("object", {}).get("label", "")).strip().lower()
        # The primary relation prompt already handles identical textual
        # categories. This supplemental route is specifically for semantic
        # aliases such as cushion/pillow, so it does not flood the graph with
        # redundant same_as edges between repeated floor/wall proposals.
        if subject_label == object_label:
            return [], None
        if any(normalize_relation(relation.relation) == "same_as" for relation in primary_relations):
            return [], {"status": "not_needed_primary_matches_same_as", "cosine_similarity": cosine}
        max_pairs = max(0, int(self.config.semantic_same_as_max_pairs))
        if max_pairs == 0 or self._semantic_same_as_calls >= max_pairs:
            return [], {"status": "skipped_max_semantic_same_as_pairs", "cosine_similarity": cosine}
        # The limit selects eligible pair attempts, not backend calls. Cache
        # hits must consume the same slot as the original fresh run; otherwise
        # replaying a complete cache reaches later pairs that were previously
        # skipped and unexpectedly invokes the model again.
        self._semantic_same_as_calls += 1

        image_digest = _image_digest(image)
        cache_key = hashlib.sha256(
            compact_json(
                {
                    "prompt_version": SEMANTIC_SAME_AS_PROMPT_VERSION,
                    "model": self.config.model_name_or_path or self.config.api_model,
                    "pair": pair.key,
                    "cosine_similarity": cosine,
                    "subject": payload.get("subject"),
                    "object": payload.get("object"),
                    "image_digest": image_digest,
                }
            ).encode("utf-8")
        ).hexdigest()
        cached = self.cache.get(cache_key)
        if cached is not None:
            try:
                response = RelationResponse.model_validate(cached.get("parsed", {}))
                relations = self._expected_relations(
                    pair,
                    response,
                    (pair.first.instance_id, "same_as", pair.second.instance_id),
                )
                return relations, {
                    "status": "cache_hit",
                    "cache_key": cache_key,
                    "cosine_similarity": cosine,
                    "parsed": cached.get("parsed"),
                    "raw_response": cached.get("raw_response"),
                }
            except ValidationError:
                logger.warning("Ignoring invalid semantic same_as cache for %s", pair.key)

        user_prompt = (
            "Decide whether these two distinct reconstructed instances have the same semantic "
            "object category/type for a 3DSSG-style same_as relation. Use the decoded descriptions, "
            "names, semantic feature similarity and optional image only as evidence. A high feature "
            "similarity is not by itself sufficient: cushion/pillow may be the same broad category, "
            "while two visually similar but semantically different objects are not. Do not output any "
            "directional, distance, contact, support, part, or attachment relation. Return exactly one "
            "same_as structural relation only when justified; otherwise return an empty list. The only "
            "allowed IDs are the two candidate IDs, and output valid JSON only.\n\n"
            + json.dumps(
                {
                    "candidate_pair": payload.get("candidate_pair"),
                    "subject": payload.get("subject"),
                    "object": payload.get("object"),
                    "semantic_feature_relation": feature,
                    "visual_evidence": payload.get("visual_evidence"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raw_response: Any = None
        parsed: RelationResponse | None = None
        last_error: str | None = None
        for attempt in range(max(0, self.config.retries) + 1):
            try:
                raw_response = self._get_backend().generate(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image=image,
                )
                parsed = _parse_response(raw_response)
                break
            except Exception as error:
                last_error = str(error)
                logger.warning(
                    "Semantic same_as review failed for %s (attempt %d): %s",
                    pair.key,
                    attempt + 1,
                    error,
                )
        if parsed is None:
            self.cache[cache_key] = {
                "parsed": RelationResponse().model_dump(),
                "raw_response": _safe_raw(raw_response),
                "error": last_error or "unknown semantic same_as error",
            }
            return [], {
                "status": "error_downgraded_to_empty",
                "cache_key": cache_key,
                "cosine_similarity": cosine,
                "error": last_error,
            }
        self.cache[cache_key] = {
            "parsed": parsed.model_dump(),
            "raw_response": _safe_raw(raw_response),
        }
        relations = self._expected_relations(
            pair,
            parsed,
            (pair.first.instance_id, "same_as", pair.second.instance_id),
        )
        return relations, {
            "status": "model_response",
            "cache_key": cache_key,
            "cosine_similarity": cosine,
            "parsed": parsed.model_dump(),
            "raw_response": _safe_raw(raw_response),
        }

    def _infer_adjudication(
        self,
        pair: CandidatePair,
        payload: dict[str, Any],
        *,
        image: str | None,
        primary_relations: list[RelationEvidence],
    ) -> tuple[list[RelationEvidence], dict[str, Any] | None]:
        hint = payload.get("structural_label_hint")
        if not self.config.structural_adjudication_enabled or not isinstance(hint, dict):
            return [], None
        if not hint.get("available"):
            return [], None
        expected = (
            str(hint.get("expected_subject_id", "")),
            normalize_relation(str(hint.get("expected_relation", ""))),
            str(hint.get("expected_object_id", "")),
        )
        if not expected[0] or not expected[1] or not expected[2]:
            return [], None
        if any(
            relation.subject_id == expected[0]
            and normalize_relation(relation.relation) == expected[1]
            and relation.object_id == expected[2]
            and relation.relation_type == "structural"
            for relation in primary_relations
        ):
            return [], {"status": "not_needed_primary_matches_hint", "hint": hint}
        max_pairs = max(0, int(self.config.structural_adjudication_max_pairs))
        if max_pairs == 0 or self._adjudication_calls >= max_pairs:
            return [], {"status": "skipped_max_adjudication_pairs", "hint": hint}
        # Count eligible pair attempts before cache lookup so cache replay
        # follows the exact same bounded subset as the fresh run.
        self._adjudication_calls += 1

        image_digest = _image_digest(image)
        cache_key = hashlib.sha256(
            compact_json(
                {
                    "prompt_version": PROMPT_VERSION,
                    "mode": "structural_adjudication",
                    "model": self.config.model_name_or_path or self.config.api_model,
                    "pair": pair.key,
                    "hint": hint,
                    "payload": payload,
                    "image_digest": image_digest,
                }
            ).encode("utf-8")
        ).hexdigest()
        cached = self.cache.get(cache_key)
        if cached is not None:
            try:
                response = RelationResponse.model_validate(cached.get("parsed", {}))
                relations = self._expected_relations(pair, response, expected)
                return relations, {
                    "status": "cache_hit",
                    "cache_key": cache_key,
                    "hint": hint,
                    "parsed": cached.get("parsed"),
                    "raw_response": cached.get("raw_response"),
                }
            except ValidationError:
                logger.warning("Ignoring invalid cached adjudication for %s", pair.key)

        user_prompt = (
            "Perform a focused structural adjudication for the exact semantic direction below. "
            "Return the one expected structural relation only if the labels and supplied geometry "
            "support it; otherwise return an empty structural_relations array. Do not output the inverse "
            "direction, spatial relations, or functional relations. The hint is not a ground-truth label "
            "and must not override missing contact, proximity, projection, containment, or support evidence. "
            f"The only admissible relation direction for this review is "
            f"{expected[0]} RELATION {expected[1]} RELATION_TARGET {expected[2]}.\n\n"
            + json.dumps(
                {
                    "candidate_pair": payload.get("candidate_pair"),
                    "subject": payload.get("subject"),
                    "object": payload.get("object"),
                    "geometry": payload.get("geometry"),
                    "relation_direction": payload.get("relation_direction"),
                    "structural_label_hint": hint,
                    "geometry_relations": payload.get("geometry_relations", []),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raw_response: Any = None
        parsed: RelationResponse | None = None
        last_error: str | None = None
        for attempt in range(max(0, self.config.retries) + 1):
            try:
                raw_response = self._get_backend().generate(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image=image,
                )
                parsed = _parse_response(raw_response)
                break
            except Exception as error:
                last_error = str(error)
                logger.warning(
                    "Structural adjudication failed for %s (attempt %d): %s",
                    pair.key,
                    attempt + 1,
                    error,
                )
        if parsed is None:
            self.cache[cache_key] = {
                "parsed": RelationResponse().model_dump(),
                "raw_response": _safe_raw(raw_response),
                "error": last_error or "unknown adjudication error",
            }
            return [], {
                "status": "error_downgraded_to_empty",
                "cache_key": cache_key,
                "hint": hint,
                "error": last_error,
                "raw_response": _safe_raw(raw_response),
            }
        self.cache[cache_key] = {
            "parsed": parsed.model_dump(),
            "raw_response": _safe_raw(raw_response),
        }
        return self._expected_relations(pair, parsed, expected), {
            "status": "model_response",
            "cache_key": cache_key,
            "hint": hint,
            "parsed": parsed.model_dump(),
            "raw_response": _safe_raw(raw_response),
        }

    def _expected_relations(
        self,
        pair: CandidatePair,
        response: RelationResponse,
        expected: tuple[str, str, str],
    ) -> list[RelationEvidence]:
        """Accept only the focused answer, repairing harmless ID omissions.

        Qwen sometimes follows the focused direction in its explanation and
        relation name but leaves the optional IDs null, or copies the
        undirected pair order into an ``attached_to`` answer.  The former is
        a formatting omission; the latter is harmless only for symmetric
        structural relations.  Never repair a directed support/part answer
        from an explicitly reversed pair.
        """

        result: list[RelationEvidence] = []
        symmetric_structural = {"attached_to", "connected_to", "same_as"}
        for proposal in response.structural_relations:
            relation_name = normalize_relation(proposal.relation)
            if relation_name != expected[1]:
                continue
            proposal_subject = str(proposal.subject_id) if proposal.subject_id else None
            proposal_object = str(proposal.object_id) if proposal.object_id else None
            if proposal_subject is None and proposal_object is None:
                subject_id, object_id = expected[0], expected[2]
            elif (proposal_subject, proposal_object) == (expected[0], expected[2]):
                subject_id, object_id = expected[0], expected[2]
            elif (
                relation_name in symmetric_structural
                and (proposal_subject, proposal_object) == (expected[2], expected[0])
            ):
                subject_id, object_id = expected[0], expected[2]
            else:
                continue
            result.append(
                RelationEvidence(
                    subject_id=subject_id,
                    relation=relation_name,
                    object_id=object_id,
                    relation_type="structural",
                    confidence=proposal.confidence,
                    source="llm",
                    evidence={"candidate_pair": list(pair.key), "focused_direction_repair": True},
                    reason=proposal.reason,
                )
            )
        return result

    def _to_relations(self, pair: CandidatePair, response: RelationResponse) -> list[RelationEvidence]:
        result: list[RelationEvidence] = []
        pair_ids = {pair.first.instance_id, pair.second.instance_id}
        for relation_type, proposals in (
            ("structural", response.structural_relations),
            ("functional", response.functional_relations),
        ):
            for proposal in proposals:
                relation = normalize_relation(proposal.relation)
                subject_id = str(proposal.subject_id or pair.first.instance_id)
                object_id = str(proposal.object_id or pair.second.instance_id)
                if subject_id not in pair_ids or object_id not in pair_ids or subject_id == object_id:
                    logger.warning("Dropping relation with IDs outside candidate pair: %s -> %s", subject_id, object_id)
                    continue
                if not self._relation_allowed(relation, relation_type):
                    continue
                result.append(
                    RelationEvidence(
                        subject_id=subject_id,
                        relation=relation,
                        object_id=object_id,
                        relation_type=relation_type,
                        confidence=proposal.confidence,
                        source="llm",
                        evidence={"candidate_pair": list(pair.key)},
                        reason=proposal.reason,
                    )
                )
        return result

    def _relation_allowed(self, relation: str, relation_type: str) -> bool:
        configured = {
            normalize_relation(value)
            for value in (
                self.config.structural_relations
                if relation_type == "structural"
                else self.config.functional_relations
            )
        }
        if relation in configured:
            return True
        return relation_type == "functional" and self.config.allow_open_vocabulary_functional_relations

    def _get_backend(self) -> RelationBackend:
        if self.backend is None:
            self.backend = self._build_backend(self.config)
        return self.backend

    @staticmethod
    def _build_backend(config: LLMConfig) -> RelationBackend:
        if config.dry_run or config.backend == "dry_run":
            return DryRunBackend()
        if config.backend == "qwen":
            return LocalQwenRelationBackend(config)
        if config.backend in {"openai", "openai_compatible"}:
            return OpenAICompatibleRelationBackend(config)
        raise ValueError(f"Unsupported relation LLM backend: {config.backend}")

    @staticmethod
    def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("Could not load relation LLM cache %s: %s", path, error)
            return {}

    def _save_cache(self) -> None:
        if self.config.dry_run:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as error:
            logger.warning("Could not save relation LLM cache %s: %s", self.cache_path, error)


def _parse_response(raw: Any) -> RelationResponse:
    if isinstance(raw, RelationResponse):
        return raw
    if isinstance(raw, BaseModel):
        return RelationResponse.model_validate(raw.model_dump())
    if isinstance(raw, dict):
        return RelationResponse.model_validate(raw)
    if not isinstance(raw, str):
        raise TypeError(f"Unsupported relation response type: {type(raw)!r}")
    text = re.sub(r"^\s*```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return RelationResponse.model_validate(value)
    raise ValueError("No valid JSON object found in relation response")


def _safe_raw(value: Any) -> Any:
    if isinstance(value, str):
        return value[:20000]
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return str(value) if value is not None else None


def _image_digest(image: str | None) -> str | None:
    """Hash visual evidence without storing the full data URL in cache/debug."""

    if not image:
        return None
    return hashlib.sha256(image.encode("utf-8")).hexdigest()
