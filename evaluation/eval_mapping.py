import argparse
import gzip
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from gt_loader import (
    BaseGTLoader,
    FunGraph3DGroundTruthLoader,
    FunThorGroundTruthLoader,
    SceneFun3DGroundTruthLoader,
)
from rich.console import Console
from rich.panel import Panel
from rich.progress import track
from rich.table import Table
from transformers import CLIPModel, CLIPProcessor

from funfact.reconstruction.object_mapping import MapObjectList

console = Console()


def compute_3d_iou(bbox1, bbox2, padding=0.0, use_iou=True):
    # Get the coordinates of the first bounding box
    bbox1_min = np.asarray(bbox1.get_min_bound()) - padding
    bbox1_max = np.asarray(bbox1.get_max_bound()) + padding

    # Get the coordinates of the second bounding box
    bbox2_min = np.asarray(bbox2.get_min_bound()) - padding
    bbox2_max = np.asarray(bbox2.get_max_bound()) + padding

    # Compute the overlap between the two bounding boxes
    overlap_min = np.maximum(bbox1_min, bbox2_min)
    overlap_max = np.minimum(bbox1_max, bbox2_max)
    overlap_size = np.maximum(overlap_max - overlap_min, 0.0)

    overlap_volume = np.prod(overlap_size)
    bbox1_volume = np.prod(bbox1_max - bbox1_min)
    bbox2_volume = np.prod(bbox2_max - bbox2_min)

    obj_1_overlap = overlap_volume / bbox1_volume
    obj_2_overlap = overlap_volume / bbox2_volume
    max_overlap = max(obj_1_overlap, obj_2_overlap)

    iou = overlap_volume / (bbox1_volume + bbox2_volume - overlap_volume)

    if use_iou:
        return iou
    else:
        return max_overlap


def load_serialized_objects(filepath: str) -> MapObjectList:
    console.print(f"[blue]Loading objects from:[/blue] {filepath}")

    with gzip.open(filepath, "rb") as f:
        data = pickle.load(f)

    # Create empty MapObjectList and load the serializable data
    objects = MapObjectList()
    objects.load_serializable(data["objects"])

    console.print(f"[green]✓[/green] Loaded {len(objects)} objects")
    return objects


def create_gt_bounding_box(gt_obj):
    """Create bounding box from ground truth object."""
    return gt_obj.point_cloud.get_axis_aligned_bounding_box()


def get_clip_embedding(texts: list[str], model, processor) -> np.ndarray:
    """Get CLIP embeddings for a list of texts"""
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        embeddings = model.get_text_features(**inputs)
    embeddings = embeddings.detach().numpy()
    norm_embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return norm_embeddings


def semantic_match_with_clip(
    pred_embedding, gt_label, all_labels, all_labels_embeddings, topk=3
) -> tuple[bool, list[str]]:
    """Check if prediction matches ground truth using pre-computed CLIP embeddings.

    Args:
        pred_embedding: Pre-computed (normalized) CLIP embedding of the predicted label, shape (D,).
        gt_label: Ground truth label to look for in the top-k matches.
        all_labels: List of all possible labels in the dataset.
        all_labels_embeddings: CLIP embeddings for ``all_labels``, shape (N, D).
        topk: Number of top matches to consider.
    """
    norm_all_labels_embeddings = all_labels_embeddings / np.linalg.norm(all_labels_embeddings, axis=1, keepdims=True)
    similarity = np.dot(norm_all_labels_embeddings, pred_embedding)
    topk_indices = np.argsort(similarity, axis=0)[-topk:][::-1]
    topk_labels = [all_labels[idx] for idx in topk_indices]

    return gt_label in topk_labels, topk_labels


def display_matching_details(matching_infos, console):
    """Display detailed matching information for all ground truth objects"""

    # Create content for the panel
    content_lines = []

    for i, info in enumerate(matching_infos):
        gt_label = info["gt_label"]
        is_functional = info["is_functional"]
        matched = info["matched"]
        geo_matches = info["candidate_detections"]

        # Color code based on match status
        if matched:
            status_color = "green"
            status_icon = "✅"
        else:
            status_color = "red"
            status_icon = "❌"

        # Object type indicator
        obj_type = "[yellow]FUNC[/yellow]" if is_functional else "[blue]OBJ[/blue]"

        # Header for each ground truth
        content_lines.append(
            f"[bold]{status_icon} GT #{i:02d}[/bold] {obj_type} [{status_color}]{gt_label}[/{status_color}]"
        )

        if not geo_matches:
            content_lines.append("  [dim]No geometric matches found[/dim]")
        else:
            content_lines.append(f"  [cyan]Found {len(geo_matches)} geometric match(es):[/cyan]")

            for j, geo_match in enumerate(geo_matches):
                obj_idx = geo_match["object_index"]
                pred_label = geo_match["label"]
                iou = geo_match["iou"]
                semantic_matched = geo_match["semantic_matched"]
                topk_labels = geo_match["topk_labels"]
                topk_str = ", ".join(topk_labels)
                is_final_match = geo_match["matched"]
                similarity = geo_match["similarity"]

                # Format the prediction info based on different scenarios
                if is_final_match:
                    # This is the final matched prediction - highlight it
                    content_lines.append(
                        f"    🎯 #{j} ID:{obj_idx:03d} | IoU:{iou:.3f} | Sim:{similarity:.3f} | {pred_label} [green](FINAL MATCH)[/green] [dim]- Top-k: {topk_str}[/dim]"
                    )
                elif semantic_matched:
                    # Semantic match but not selected as final (better candidate exists)
                    content_lines.append(
                        f"    ✓  #{j} ID:{obj_idx:03d} | IoU:{iou:.3f} | Sim:{similarity:.3f} | {pred_label} [yellow](semantic match, not selected)[/yellow] [dim]- Top-k: {topk_str}[/dim]"
                    )
                else:
                    # Geometric match but semantic mismatch
                    content_lines.append(
                        f"    [dim]   #{j} ID:{obj_idx:03d} | IoU:{iou:.3f} | Sim:{similarity:.3f} | {pred_label}[/dim] [red](semantic mismatch)[/red] [dim]- Top-k: {topk_str}[/dim]"
                    )

        # Add spacing between ground truth objects
        if i < len(matching_infos):
            content_lines.append("")

    # Join all content and display in a panel
    content = "\n".join(content_lines)
    console.print(Panel(content, title="📋 Detailed Matching Results", border_style="cyan", padding=(1, 2)))


def create_gt_loader(dataset_type: str, metadata: dict) -> BaseGTLoader:
    """Factory function to create the appropriate ground truth loader.

    Args:
        dataset_type: Type of dataset ("funthor", "fungraph3d", or "scenefun3d")
        metadata: Scene metadata dict containing at least "root_path" and "scene"

    Returns:
        Appropriate GTLoader instance
    """
    root_path = metadata["root_path"]
    scene = metadata["scene"]

    if dataset_type.lower() == "fungraph3d":
        return FunGraph3DGroundTruthLoader(root_path, scene)
    elif dataset_type.lower() == "funthor":
        return FunThorGroundTruthLoader(root_path, scene, use_visible_subset=True)
    elif dataset_type.lower() == "scenefun3d":
        return SceneFun3DGroundTruthLoader(root_path, scene, metadata["video"])
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}. Must be 'funthor', 'fungraph3d', or 'scenefun3d'")


def load_scene_metadata(exp_folder: Path) -> dict:
    """Load the scene metadata written by the pipeline into the experiment log root."""
    metadata_path = exp_folder / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Scene metadata not found: {metadata_path}. Expected a 'metadata.json' written by the pipeline."
        )
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    console.print(
        f"[green]✓[/green] Loaded scene metadata: dataset=[yellow]{metadata['dataset_type']}[/yellow] "
        f"scene=[yellow]{metadata['scene']}[/yellow]"
    )
    return metadata


def evaluate_mapping(args):
    # The paper protocol uses the actual axis-aligned 3D IoU and accepts any
    # positive overlap. The legacy evaluator keeps the previous max-overlap
    # ratio plus threshold behavior for backwards compatibility.
    if args.protocol == "paper" and args.iou_threshold is None:
        args.iou_threshold = 0.0
    elif args.iou_threshold is None:
        args.iou_threshold = 0.1

    # Resolve paths and load scene metadata
    exp_folder = Path(args.exp_folder)
    objects_path = exp_folder / "object_scene_graph" / args.objects_list

    metadata = load_scene_metadata(exp_folder)

    # Create ground truth loader from metadata
    gt_loader = create_gt_loader(dataset_type=metadata["dataset_type"], metadata=metadata)

    # Load ground truth data
    gt_objects = gt_loader.get_objects()
    scene_pointcloud = gt_loader.get_scene_pointcloud()
    all_labels = gt_loader.get_all_labels()

    # Load detected objects
    detected_objects = load_serialized_objects(str(objects_path))

    # Initialize CLIP model
    # The Table 1 runner pre-downloads this checkpoint. Keep evaluation fully
    # offline so a transient Hugging Face HEAD request cannot stop a long batch.
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16", local_files_only=True)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16", local_files_only=True)

    # Get label embeddings - always try to load pre-computed embeddings first for performance
    try:
        console.print("[cyan]Attempting to load pre-computed label embeddings...[/cyan]")
        all_labels_embeddings = gt_loader.load_all_labels_embeddings()
        console.print(f"[green]✓[/green] Loaded pre-computed embeddings with shape {all_labels_embeddings.shape}")
    except NotImplementedError as e:
        console.print(f"[yellow]{e}[/yellow]")
        console.print("[cyan]Computing CLIP embeddings for all labels...[/cyan]")
        all_labels_embeddings = get_clip_embedding(all_labels, model, processor)

    # All GT label embeddings
    gt_labels = [obj.label for obj in gt_objects]
    gt_labels_embeddings = get_clip_embedding(gt_labels, model, processor)

    # All detected object label embeddings
    detected_labels = [obj_data["name"] for obj_data in detected_objects]
    detected_labels_embeddings = get_clip_embedding(detected_labels, model, processor)

    # Initialize counters
    num_correct_object = 0
    num_correct_functional = 0
    num_total_object = 0
    num_total_functional = 0

    matched_objects = set()
    matching_infos = []

    console.print("[cyan]Evaluating object mapping performance...[/cyan]")

    for gt_idx, gt_obj in track(enumerate(gt_objects), description="Processing ground truth objects"):
        gt_label = gt_obj.label
        is_functional = gt_obj.is_functional

        if is_functional:
            num_total_functional += 1
        else:
            num_total_object += 1

        # Create ground truth bounding box
        gt_bbox = create_gt_bounding_box(gt_obj)

        # Ground truth matching info
        matching_info = {
            "gt_label": gt_label,
            "is_functional": is_functional,
            "matched": False,
            "candidate_detections": [],
        }

        # The paper protocol keeps the first geometrically overlapping
        # prediction in serialized prediction order. Semantic ranking is
        # applied after that geometric choice. The legacy protocol considers
        # all candidates and chooses the best semantic candidate.
        for obj_idx, obj_data in enumerate(detected_objects):
            if args.exclusive_matching and obj_idx in matched_objects:
                continue

            # Object and interactive-element recalls are reported as separate
            # categories in the paper. When enabled, prevent a parent object
            # from being selected for a functional-part GT (or vice versa)
            # merely because their 3D boxes overlap.
            if args.category_aware:
                predicted_is_object = bool(obj_data.get("is_object", 1))
                if predicted_is_object == is_functional:
                    continue

            pred_bbox = obj_data["pcd"].get_axis_aligned_bounding_box()
            iou = compute_3d_iou(gt_bbox, pred_bbox, use_iou=args.protocol == "paper")

            if iou > args.iou_threshold:
                # Geometric match found
                pred_label = obj_data["name"]

                # Semantic match using pre-computed CLIP embeddings
                is_matched, topk_labels = semantic_match_with_clip(
                    detected_labels_embeddings[obj_idx], gt_label, all_labels, all_labels_embeddings, args.topk
                )

                # Geometric matched object information
                candidate_detection = {
                    "object_index": obj_idx,
                    "label": pred_label,
                    "iou": iou,
                    "topk_labels": topk_labels,
                    "semantic_matched": is_matched,
                    "similarity": float(np.dot(detected_labels_embeddings[obj_idx], gt_labels_embeddings[gt_idx])),
                    "matched": False,  # Will be updated if this is the final matched object
                }

                # Add detected object to the GT matching info
                matching_info["candidate_detections"].append(candidate_detection)

                if args.protocol == "paper":
                    break

        if matching_info["candidate_detections"]:
            if args.protocol != "paper":
                matching_info["candidate_detections"].sort(
                    key=lambda x: (x["semantic_matched"], 0.8 * x["similarity"] + 0.2 * x["iou"]), reverse=True
                )
            if matching_info["candidate_detections"][0]["semantic_matched"]:
                # Final match found
                matching_info["matched"] = True
                matching_info["candidate_detections"][0]["matched"] = True

                # Mark detection as matched globally to avoid double counting
                obj_idx = matching_info["candidate_detections"][0]["object_index"]
                matched_objects.add(obj_idx)

                # Update counters
                if is_functional:
                    num_correct_functional += 1
                else:
                    num_correct_object += 1

        matching_infos.append(matching_info)

    # Display detailed matching information
    display_matching_details(matching_infos, console)

    # Print results
    console.print()

    # Create results table
    table = Table(title="🎯 Evaluation Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green", justify="center")
    table.add_column("Percentage", style="yellow", justify="center")

    obj_recall = num_correct_object / num_total_object if num_total_object > 0 else 0
    func_recall = num_correct_functional / num_total_functional if num_total_functional > 0 else 0
    overall_recall = (
        (num_correct_object + num_correct_functional) / (num_total_object + num_total_functional)
        if (num_total_object + num_total_functional) > 0
        else 0
    )
    table.add_row(f"Top-{args.topk} Object Recall", f"{num_correct_object}/{num_total_object}", f"{obj_recall:.2%}")
    table.add_row(
        f"Top-{args.topk} Functional Elements Recall",
        f"{num_correct_functional}/{num_total_functional}",
        f"{func_recall:.2%}",
    )
    table.add_row(
        f"Top-{args.topk} Overall Recall",
        f"{num_correct_object + num_correct_functional}/{num_total_object + num_total_functional}",
        f"{overall_recall:.2%}",
    )

    console.print(table)

    # Additional info panel
    info_text = f"Dataset: [yellow]{metadata['dataset_type']}[/yellow]\n"
    info_text += f"Protocol: [yellow]{args.protocol}[/yellow]\n"
    info_text += f"IoU Threshold: [yellow]{args.iou_threshold}[/yellow]\n"
    info_text += f"Matched Objects: [green]{len(matched_objects)}[/green]/[blue]{len(detected_objects)}[/blue]\n"
    info_text += f"Exclusive Matching: [yellow]{args.exclusive_matching}[/yellow]\n"

    console.print(Panel(info_text, title="📊 Configuration & Statistics", border_style="blue"))

    # Save results if requested
    if args.save_result:
        # Create evaluation folder under the experiment log root
        eval_folder = exp_folder / "evaluation"
        eval_folder.mkdir(exist_ok=True)

        # Prepare evaluation results
        eval_results = {
            "input_parameters": {
                "dataset": metadata["dataset_type"],
                "root_path": metadata["root_path"],
                "scene": metadata["scene"],
                "objects_path": str(objects_path),
                "protocol": args.protocol,
                "category_aware": args.category_aware,
                "exclusive_matching": args.exclusive_matching,
                "topk": args.topk,
                "iou_threshold": args.iou_threshold,
                "timestamp": datetime.now().isoformat(),
            },
            "evaluation_metrics": {
                "num_correct_object": num_correct_object,
                "num_correct_functional": num_correct_functional,
                "num_total_object": num_total_object,
                "num_total_functional": num_total_functional,
                "object_recall": obj_recall,
                "functional_elements_recall": func_recall,
                "overall_recall": overall_recall,
            },
            "matching_results": matching_infos,
        }

        # Save to JSON file
        exclusive_suffix = "_exclusive" if args.exclusive_matching else ""
        iou_suffix = f"_iou_{args.iou_threshold}".replace(".", "_")
        topk_suffix = f"_top_{args.topk}"
        protocol_suffix = "_paper" if args.protocol == "paper" else ""
        category_suffix = "_category" if args.category_aware else ""
        result_name = (
            f"eval_mapping_result{topk_suffix}{iou_suffix}{exclusive_suffix}{protocol_suffix}"
            f"{category_suffix}.json"
        )
        result_file = eval_folder / result_name
        with open(result_file, "w") as f:
            json.dump(eval_results, f, indent=2)

        console.print(f"[green]✓[/green] Evaluation results saved to: {result_file}")

    # Launch debug visualizer
    if args.visualize:
        console.print("\n[cyan]Launching debug visualizer...[/cyan]")
        from visualize_side_by_side import EvaluationDebugVisualizer

        visualizer = EvaluationDebugVisualizer()
        visualizer.load_evaluation_data(
            scene_pointcloud,
            gt_objects,
            detected_objects,
            matching_infos=matching_infos,
        )
        visualizer.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp-folder",
        type=str,
        required=True,
        help="Path to experiment log root folder (must contain metadata.json written by the pipeline)",
    )
    parser.add_argument(
        "--objects-list",
        type=str,
        default="frame_final_objects.pkl.gz",
        help="Name of the serialized detected objects file (default: frame_final_objects.pkl.gz)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="Top-k for recall calculation",
    )
    parser.add_argument(
        "--protocol",
        choices=("legacy", "paper"),
        default="legacy",
        help="Mapping protocol: legacy repository behavior or the paper's first-overlap protocol.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="Geometric threshold; defaults to 0.1 for legacy and 0.0 for paper protocol.",
    )
    parser.add_argument(
        "--exclusive-matching",
        default=False,
        action="store_true",
        help="Each detected object can only match to one ground truth object",
    )
    parser.add_argument(
        "--category-aware",
        action="store_true",
        help="Match object GTs only to predicted objects and functional GTs only to predicted parts.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Launch debug visualizer after evaluation",
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="Save evaluation results to JSON file",
    )

    args = parser.parse_args()

    evaluate_mapping(args)
