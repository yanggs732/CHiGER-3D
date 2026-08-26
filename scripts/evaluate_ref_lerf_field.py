"""Evaluate a trained field with the official Ref-LERF mean-IoU protocol."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer

from funfact.gaussian_scene.clip_features import CLIPFeatureExtractor, masked_expanded_crop, prompt_ensemble
from funfact.gaussian_scene.camera import camera_code
from funfact.gaussian_scene.graphdeco import load_graphdeco_checkpoint
from funfact.gaussian_scene.model import ReferringField
from funfact.gaussian_scene.rasterizer import rasterize_gaussians
from funfact.ref_lerf import RefLERFScene, RefLERFView


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ref-LERF referring masks")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rgb-checkpoint", type=Path, required=True)
    parser.add_argument("--field-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--prototype-reduction", choices=("max", "mean"), default="max")
    parser.add_argument("--visual-prototypes", action="store_true")
    parser.add_argument("--visual-prototype-top-k", type=int, default=8)
    parser.add_argument("--visual-prototype-margin", type=float, default=0.5)
    parser.add_argument("--visual-score-weight", type=float, default=1.0)
    parser.add_argument(
        "--lexical-score-weight",
        type=float,
        default=0.0,
        help="Fuse train-only character TF-IDF scores with CLIP query routing",
    )
    parser.add_argument(
        "--query-route-cache",
        type=Path,
        help="Optional Qwen/LLM query-to-category JSON generated without test-mask labels",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-online", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument(
        "--camera-consensus-weight",
        type=float,
        default=0.0,
        help=(
            "Blend the query-view Gaussian logits with logits predicted from "
            "nearby training-camera poses. Only camera calibration is used; "
            "no training or test mask is read by the consensus operation."
        ),
    )
    parser.add_argument(
        "--camera-consensus-neighbors",
        type=int,
        default=1,
        help="Number of nearest training cameras used by camera consensus",
    )
    parser.add_argument(
        "--camera-residual-weight",
        type=float,
        default=1.0,
        help=(
            "Interpolate from the zero-camera logits (0) to the conditioned "
            "logits (1). The no-camera ablation is invariant to this option."
        ),
    )
    return parser.parse_args()


@torch.inference_mode()
def encode_prototypes(
    scene: RefLERFScene,
    extractor: CLIPFeatureExtractor,
    *,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    sentences = scene.sentence_prototypes()
    result: dict[str, torch.Tensor] = {}
    for category in scene.categories:
        # Category prompts provide a stable semantic anchor.  Training
        # descriptions add attributes and spatial wording without reading any
        # held-out test expression.
        texts = prompt_ensemble(category)
        texts.extend(sorted(set(sentences.get(category, []))))
        chunks = [extractor.text_features(texts[start : start + batch_size]) for start in range(0, len(texts), batch_size)]
        result[category] = F.normalize(torch.cat(chunks, dim=0), dim=-1)
    return result


@torch.inference_mode()
def encode_visual_prototypes(
    scene: RefLERFScene,
    extractor: CLIPFeatureExtractor,
    *,
    top_k: int,
    margin: float,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Build frozen CLIP image prototypes from training masks only."""
    if top_k <= 0:
        raise ValueError("visual prototype top-k must be positive")
    result: dict[str, torch.Tensor] = {}
    for category in scene.categories:
        candidates: list[tuple[int, RefLERFView, np.ndarray]] = []
        for view in scene.train_views:
            item = next((value for value in view.objects if value.category == category), None)
            if item is None:
                continue
            mask_path = view.mask_root / item.segmentation
            if not mask_path.exists():
                continue
            mask = np.asarray(Image.open(mask_path).convert("L")) > 0
            area = int(mask.sum())
            if area:
                candidates.append((area, view, mask))
        candidates.sort(key=lambda value: value[0], reverse=True)
        crops: list[Image.Image] = []
        for _, view, mask in candidates[:top_k]:
            color_image = Image.open(view.image_path).convert("RGB")
            if mask.shape != (color_image.height, color_image.width):
                mask = np.asarray(
                    Image.fromarray(mask.astype(np.uint8) * 255).resize(
                        color_image.size, resample=Image.Resampling.NEAREST
                    )
                ) > 0
            ys, xs = np.nonzero(mask)
            bbox = np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
            crops.append(
                masked_expanded_crop(np.asarray(color_image), mask, bbox, margin=margin)
            )
        if not crops:
            continue
        chunks = [
            extractor.image_features(crops[start : start + batch_size])
            for start in range(0, len(crops), batch_size)
        ]
        result[category] = F.normalize(torch.cat(chunks, dim=0).mean(dim=0), dim=0)
    return result


def encode_lexical_prototypes(
    scene: RefLERFScene,
) -> tuple[TfidfVectorizer, object, dict[str, list[int]]]:
    """Fit a deterministic character n-gram router on training text only."""
    descriptions = scene.sentence_prototypes()
    texts: list[str] = []
    category_rows: dict[str, list[int]] = defaultdict(list)
    for category in scene.categories:
        for text in [category, *sorted(set(descriptions.get(category, [])))]:
            category_rows[category].append(len(texts))
            texts.append(text)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix, dict(category_rows)


@torch.inference_mode()
def route_query(
    query: str,
    extractor: CLIPFeatureExtractor,
    prototypes: dict[str, torch.Tensor],
    *,
    reduction: str,
    visual_prototypes: dict[str, torch.Tensor] | None = None,
    visual_weight: float = 1.0,
    lexical_prototypes: tuple[TfidfVectorizer, object, dict[str, list[int]]] | None = None,
    lexical_weight: float = 0.0,
) -> tuple[str, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    query_feature = F.normalize(extractor.text_features([query]), dim=-1)
    text_scores: dict[str, float] = {}
    for category, features in prototypes.items():
        similarities = query_feature @ features.transpose(0, 1)
        value = similarities.max() if reduction == "max" else similarities.mean()
        text_scores[category] = float(value)
    categories = list(prototypes)
    lexical_scores: dict[str, float] = {}
    combined_values = torch.tensor([text_scores[value] for value in categories])
    if lexical_prototypes is not None and lexical_weight > 0:
        vectorizer, matrix, category_rows = lexical_prototypes
        similarities = (vectorizer.transform([query]) @ matrix.transpose()).toarray()[0]
        lexical_scores = {
            category: float(max(similarities[index] for index in category_rows[category]))
            for category in categories
        }
        lexical_values = torch.tensor([lexical_scores[value] for value in categories])
        combined_values = (
            (combined_values - combined_values.mean())
            / combined_values.std(unbiased=False).clamp_min(1e-6)
            + float(lexical_weight)
            * (lexical_values - lexical_values.mean())
            / lexical_values.std(unbiased=False).clamp_min(1e-6)
        )
    if not visual_prototypes:
        scores = {category: float(combined_values[index]) for index, category in enumerate(categories)}
        return max(scores, key=scores.get), scores, text_scores, {}, lexical_scores

    visual_scores = {
        category: float(query_feature.squeeze(0) @ visual_prototypes[category])
        if category in visual_prototypes else -1.0
        for category in categories
    }
    visual_values = torch.tensor([visual_scores[value] for value in categories])
    combined_values = (combined_values - combined_values.mean()) / combined_values.std(unbiased=False).clamp_min(1e-6)
    visual_values = (visual_values - visual_values.mean()) / visual_values.std(unbiased=False).clamp_min(1e-6)
    combined_values = combined_values + float(visual_weight) * visual_values
    scores = {category: float(combined_values[index]) for index, category in enumerate(categories)}
    return max(scores, key=scores.get), scores, text_scores, visual_scores, lexical_scores


def binary_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    intersection = np.logical_and(prediction, target).sum(dtype=np.int64)
    union = np.logical_or(prediction, target).sum(dtype=np.int64)
    return float(intersection / union) if union else 1.0


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.camera_consensus_weight <= 1.0:
        raise ValueError("--camera-consensus-weight must be in [0, 1]")
    if args.camera_consensus_neighbors <= 0:
        raise ValueError("--camera-consensus-neighbors must be positive")
    if not 0.0 <= args.camera_residual_weight <= 1.0:
        raise ValueError("--camera-residual-weight must be in [0, 1]")
    device = torch.device(args.device)
    scene = RefLERFScene(args.scene)
    base, rgb_metadata = load_graphdeco_checkpoint(args.rgb_checkpoint, device=device)
    field, metadata = ReferringField.load(args.field_checkpoint, device=device)
    base.eval()
    field.eval()
    categories = [str(value) for value in metadata.get("categories", [])]
    if categories != scene.categories:
        raise ValueError("Field checkpoint categories do not match this Ref-LERF scene")
    render_width = int(metadata.get("render_width", 320))
    scene_center = torch.as_tensor(metadata["scene_center"], dtype=torch.float32, device=device)
    scene_scale = float(metadata["scene_scale"])
    extractor = CLIPFeatureExtractor(
        args.clip_model,
        device=device,
        local_files_only=not args.clip_online,
    )
    prototypes = encode_prototypes(scene, extractor)
    visual_prototypes = (
        encode_visual_prototypes(
            scene,
            extractor,
            top_k=args.visual_prototype_top_k,
            margin=args.visual_prototype_margin,
        )
        if args.visual_prototypes else None
    )
    lexical_prototypes = encode_lexical_prototypes(scene) if args.lexical_score_weight > 0 else None
    cached_routes: dict[str, dict[str, object]] = {}
    if args.query_route_cache:
        with args.query_route_cache.open("r", encoding="utf-8") as handle:
            route_payload = json.load(handle)
        for row in route_payload.get("routes", []):
            query = str(row.get("query", "")).strip()
            category = str(row.get("category", "")).strip()
            if query and category in categories:
                cached_routes[query] = row
    category_to_index = {category: index for index, category in enumerate(categories)}
    output_masks = args.output.parent / "predictions"
    if args.save_masks:
        output_masks.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, object]] = []
    by_category: dict[str, list[float]] = defaultdict(list)
    oracle_ious: list[float] = []
    routing_correct = 0
    routing_total = 0
    base_xyz = base.xyz.detach()
    base_scales = base.log_scales.detach()
    base_opacity = base.opacity_logits.detach()
    base_rotations = base.rotation.detach()

    # Camera-conditioned fields can extrapolate when a held-out pose is far
    # from the training trajectory.  Interpolating their per-Gaussian logits
    # with nearby *training-camera* predictions provides a label-free local
    # prior.  For the no-camera ablation every field prediction is identical,
    # so this exact code path provably leaves its output unchanged.
    train_cameras = [
        view.camera(device=str(device), max_width=render_width)
        for view in scene.train_views
    ]
    train_camera_codes = torch.stack(
        [
            camera_code(value, scene_center=scene_center, scene_scale=scene_scale)
            for value in train_cameras
        ],
        dim=0,
    )

    for view in scene.test_views:
        camera = view.camera(device=str(device), max_width=render_width)
        fused = field(camera, scene_center=scene_center, scene_scale=scene_scale)
        logits = field.mask_logits(fused)
        if args.camera_residual_weight < 1.0:
            base_fused = field(
                camera,
                scene_center=scene_center,
                scene_scale=scene_scale,
                camera_conditioning_scale=0.0,
            )
            base_logits = field.mask_logits(base_fused)
            logits = base_logits.lerp(logits, float(args.camera_residual_weight))
        if args.camera_consensus_weight > 0:
            query_code = camera_code(
                camera,
                scene_center=scene_center,
                scene_scale=scene_scale,
            )
            distances = (train_camera_codes - query_code.unsqueeze(0)).square().mean(dim=1)
            neighbor_count = min(args.camera_consensus_neighbors, len(train_cameras))
            neighbor_indices = distances.topk(neighbor_count, largest=False).indices.tolist()
            consensus_logits = torch.zeros_like(logits)
            for neighbor_index in neighbor_indices:
                neighbor_fused = field(
                    train_cameras[neighbor_index],
                    scene_center=scene_center,
                    scene_scale=scene_scale,
                )
                consensus_logits.add_(field.mask_logits(neighbor_fused))
            consensus_logits.div_(float(neighbor_count))
            weight = float(args.camera_consensus_weight)
            logits = logits.lerp(consensus_logits, weight)
        rendered = rasterize_gaussians(
            base_xyz,
            base_scales,
            base_opacity,
            camera,
            features=logits,
            rotations=base_rotations,
            backend="native",
        )
        probabilities = (rendered.image.sigmoid() * rendered.alpha.unsqueeze(0)).detach().cpu().numpy()
        for item in view.objects:
            gt_path = view.mask_root / item.segmentation
            if not gt_path.exists():
                continue
            ground_truth_image = Image.open(gt_path).convert("L")
            if ground_truth_image.size != (camera.width, camera.height):
                ground_truth_image = ground_truth_image.resize(
                    (camera.width, camera.height), resample=Image.Resampling.NEAREST
                )
            ground_truth = np.asarray(ground_truth_image) > 0
            # Match ReferSplat's official script: empty GT masks are excluded.
            if not np.any(ground_truth):
                continue
            for sentence in item.sentences:
                cached_route = cached_routes.get(sentence)
                if cached_route is not None:
                    routed_category = str(cached_route["category"])
                    confidence = float(cached_route.get("confidence", 1.0))
                    routing_scores = {category: 0.0 for category in categories}
                    routing_scores[routed_category] = confidence
                    text_scores = routing_scores
                    visual_scores = {}
                    lexical_scores = {}
                    route_source = "query_route_cache"
                else:
                    routed_category, routing_scores, text_scores, visual_scores, lexical_scores = route_query(
                        sentence,
                        extractor,
                        prototypes,
                        reduction=args.prototype_reduction,
                        visual_prototypes=visual_prototypes,
                        visual_weight=args.visual_score_weight,
                        lexical_prototypes=lexical_prototypes,
                        lexical_weight=args.lexical_score_weight,
                    )
                    route_source = "clip_lexical_fusion" if lexical_prototypes is not None else "clip_prototypes"
                routing_total += 1
                routing_correct += int(routed_category == item.category)
                predicted = probabilities[category_to_index[routed_category]] >= args.threshold
                oracle = probabilities[category_to_index[item.category]] >= args.threshold
                iou = binary_iou(predicted, ground_truth)
                oracle_iou = binary_iou(oracle, ground_truth)
                by_category[item.category].append(iou)
                oracle_ious.append(oracle_iou)
                sample = {
                    "frame": view.frame_id,
                    "query": sentence,
                    "gt_category": item.category,
                    "routed_category": routed_category,
                    "routing_correct": routed_category == item.category,
                    "route_source": route_source,
                    "routing_score": routing_scores[routed_category],
                    "gt_category_score": routing_scores[item.category],
                    "text_routing_score": text_scores[routed_category],
                    "gt_text_score": text_scores[item.category],
                    "visual_routing_score": visual_scores.get(routed_category),
                    "gt_visual_score": visual_scores.get(item.category),
                    "lexical_routing_score": lexical_scores.get(routed_category),
                    "gt_lexical_score": lexical_scores.get(item.category),
                    "iou": iou,
                    "oracle_category_iou": oracle_iou,
                    "gt_pixels": int(ground_truth.sum()),
                    "pred_pixels": int(predicted.sum()),
                }
                samples.append(sample)
                if args.save_masks:
                    mask_dir = output_masks / view.frame_id
                    mask_dir.mkdir(parents=True, exist_ok=True)
                    safe_category = item.category.replace("/", "_")
                    Image.fromarray(predicted.astype(np.uint8) * 255, mode="L").save(
                        mask_dir / f"{safe_category}.png"
                    )

    mean_iou = float(np.mean([float(item["iou"]) for item in samples])) if samples else 0.0
    report = {
        "protocol": "official Ref-LERF query-view mIoU; empty GT masks excluded",
        "scene": scene.name,
        "samples": len(samples),
        "mean_iou": mean_iou,
        "mean_iou_percent": 100.0 * mean_iou,
        "oracle_category_mean_iou": float(np.mean(oracle_ious)) if oracle_ious else 0.0,
        "text_routing_accuracy": routing_correct / routing_total if routing_total else 0.0,
        "routing_correct": routing_correct,
        "routing_total": routing_total,
        "threshold": args.threshold,
        "prototype_reduction": args.prototype_reduction,
        "visual_prototypes": args.visual_prototypes,
        "visual_prototype_top_k": args.visual_prototype_top_k if args.visual_prototypes else None,
        "visual_prototype_margin": args.visual_prototype_margin if args.visual_prototypes else None,
        "visual_score_weight": args.visual_score_weight if args.visual_prototypes else None,
        "lexical_score_weight": args.lexical_score_weight,
        "query_route_cache": str(args.query_route_cache) if args.query_route_cache else None,
        "camera_consensus_weight": args.camera_consensus_weight,
        "camera_consensus_neighbors": (
            args.camera_consensus_neighbors if args.camera_consensus_weight > 0 else None
        ),
        "camera_residual_weight": args.camera_residual_weight,
        "cached_routes_used": sum(item["route_source"] == "query_route_cache" for item in samples),
        "test_views": len(scene.test_views),
        "categories": categories,
        "by_category": {
            category: {"samples": len(values), "mean_iou": float(np.mean(values))}
            for category, values in sorted(by_category.items())
        },
        "field_metadata": metadata,
        "rgb_metadata": rgb_metadata,
        "results": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "scene": scene.name,
                "samples": len(samples),
                "mIoU": report["mean_iou_percent"],
                "oracle_category_mIoU": 100.0 * float(report["oracle_category_mean_iou"]),
                "text_routing_accuracy": report["text_routing_accuracy"],
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
