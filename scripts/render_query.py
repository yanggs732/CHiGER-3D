"""Render an open-vocabulary CLIP text query from a trained referring field."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from funfact.gaussian_scene import CameraView, GaussianScene, ReferringField
from funfact.gaussian_scene.clip_features import CLIPFeatureExtractor, encode_text_query, prompt_ensemble
from funfact.gaussian_scene.initialization import scene_stats
from funfact.gaussian_scene.rasterizer import rasterize_gaussians
from funfact.semantic_dataset import SemanticSceneDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a CLIP open-vocabulary query mask.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rgb-checkpoint", type=Path, required=True)
    parser.add_argument("--field-checkpoint", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--frame-index", type=int, default=None)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument(
        "--score-center",
        type=float,
        default=0.15,
        help="Cosine-similarity center used to turn CLIP relevance into a soft mask.",
    )
    parser.add_argument(
        "--render-width",
        type=int,
        default=None,
        help="Render width; defaults to the width stored in the field checkpoint.",
    )
    parser.add_argument("--max-radius", type=int, default=8)
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument(
        "--query-mode",
        choices=("instance-mask", "dense-clip"),
        default="instance-mask",
        help="Match text to exported instance labels and render their masks, or use the dense CLIP field.",
    )
    parser.add_argument(
        "--label-margin",
        type=float,
        default=0.03,
        help="Include labels whose CLIP text score is within this margin of the best label.",
    )
    parser.add_argument("--max-labels", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-online", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = SemanticSceneDataset(args.dataset, split="all")
    frame_index = args.frame_index if args.frame_index is not None else dataset.frame_indices[0]
    frame = dataset.frame(frame_index)
    base, _ = GaussianScene.load(args.rgb_checkpoint, device=device)
    base.freeze_geometry_and_rgb()
    field, field_metadata = ReferringField.load(args.field_checkpoint, device=device)
    base.eval()
    field.eval()
    center, scale = scene_stats(base.xyz)
    render_width = args.render_width
    if render_width is None:
        render_width = int(field_metadata.get("render_width", 640))
    camera = CameraView.from_frame(frame, device=device, max_width=render_width)
    fused = field(camera, scene_center=center, scene_scale=scale)
    if args.query_mode == "instance-mask":
        manifest_instances = {
            str(item["global_instance_id"]): item for item in dataset.manifest.get("instances", [])
        }
        instance_ids = [str(value) for value in field_metadata.get("instance_ids", [])]
        if not instance_ids:
            instance_ids = list(manifest_instances)
        names = [str(manifest_instances.get(instance_id, {}).get("name", instance_id)) for instance_id in instance_ids]
        extractor = CLIPFeatureExtractor(
            args.clip_model,
            device=device,
            local_files_only=not args.clip_online,
        )
        query_feature = F.normalize(
            extractor.text_features(prompt_ensemble(args.query, raw=args.raw_prompt)).mean(dim=0, keepdim=True), dim=-1
        )
        label_prompts = [prompt for name in names for prompt in prompt_ensemble(name, raw=args.raw_prompt)]
        label_features = extractor.text_features(label_prompts).reshape(
            len(names), -1, extractor.model.config.projection_dim
        )
        label_features = F.normalize(label_features.mean(dim=1), dim=-1)
        label_scores = (label_features @ query_feature.transpose(0, 1)).squeeze(1)
        best_score = float(label_scores.max().item())
        selected = [
            index for index, score in enumerate(label_scores.tolist())
            if score >= best_score - max(args.label_margin, 0.0)
        ]
        selected.sort(key=lambda index: float(label_scores[index]), reverse=True)
        if args.max_labels > 0:
            selected = selected[: args.max_labels]
        if not selected:
            selected = [int(label_scores.argmax().item())]
        selected_channels = [index for index in selected if index < field.num_instances]
        logits = field.mask_logits(fused, selected_channels)
        result = rasterize_gaussians(
            base.xyz.detach(),
            base.log_scales.detach(),
            base.opacity_logits.detach(),
            camera,
            features=logits,
            max_radius=args.max_radius,
        )
        # Text selects the semantic instance(s); the learned mask head supplies
        # the spatial support.  This avoids the scene-wide bias of a dense CLIP
        # cosine field while preserving open-vocabulary label matching.
        probability = (torch.sigmoid(result.image) * result.alpha).amax(dim=0).detach().cpu().numpy()
        selected_names = [f"{names[index]} ({label_scores[index].item():.3f})" for index in selected]
        print(f"Matched query '{args.query}' to: {', '.join(selected_names)}")
    else:
        text_feature = encode_text_query(
            args.clip_model,
            args.query,
            device=device,
            raw=args.raw_prompt,
            local_files_only=not args.clip_online,
        )
        scores = field.query_scores(fused, text_feature).squeeze(1)
        result = rasterize_gaussians(
            base.xyz.detach(),
            base.log_scales.detach(),
            base.opacity_logits.detach(),
            camera,
            features=scores[:, None],
            max_radius=args.max_radius,
        )
        # CLIP cosine similarity is not a probability and is usually positive
        # for unrelated image/text pairs.  Center it before applying the
        # temperature; otherwise sigmoid(positive_cosine / 0.07) saturates the
        # whole frame.
        probability = (
            torch.sigmoid((result.image[0] - args.score_center) / max(args.temperature, 1e-5)) * result.alpha
        ).detach().cpu().numpy()
    binary = (probability >= args.threshold).astype(np.uint8) * 255
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output.with_suffix(".npy"), probability.astype(np.float32))
    Image.fromarray(binary, mode="L").save(args.output.with_suffix(".png"))
    # Export the frame-aligned score for downstream evaluation/debugging.
    alpha_path = args.output.with_name(args.output.stem + "_alpha.npy")
    np.save(alpha_path, result.alpha.detach().cpu().numpy().astype(np.float32))
    print(f"Rendered query '{args.query}' on frame {frame_index} to {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
