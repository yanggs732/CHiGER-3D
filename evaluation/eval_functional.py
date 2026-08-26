import argparse
import gzip
import json
import pickle
from collections import defaultdict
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
from sentence_transformers import SentenceTransformer
from transformers import BertModel, BertTokenizer

from funfact.reconstruction.object_mapping import MapObjectList

console = Console()


def encode_texts_with_bert(texts: list[str], tokenizer: BertTokenizer, model: BertModel) -> np.ndarray:
    """
    Encode texts using BERT model with mean pooling.

    Args:
        texts: list of text strings to encode
        tokenizer: BERT tokenizer
        model: BERT model

    Returns:
        numpy array of embeddings with shape (len(texts), embedding_dim)
    """
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1).detach().numpy()

    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)  # Normalize
    return embeddings


def encode_texts_with_sentence_transformer(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    """
    Encode texts using SentenceTransformer model.

    Args:
        texts: list of text strings to encode
        model: SentenceTransformer model

    Returns:
        numpy array of embeddings with shape (len(texts), embedding_dim)
    """
    embeddings = model.encode(texts, convert_to_numpy=True)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)  # Normalize
    return embeddings


def load_serialized_objects(filepath: str) -> MapObjectList:
    console.print(f"[blue]Loading objects from:[/blue] {filepath}")

    with gzip.open(filepath, "rb") as f:
        data = pickle.load(f)

    # Create empty MapObjectList and load the serializable data
    objects = MapObjectList()
    objects.load_serializable(data["objects"])

    console.print(f"[green]✓[/green] Loaded {len(objects)} objects")
    return objects


def load_mapping_results(filepath: str) -> dict:
    """Load the evaluation mapping results from JSON file"""
    console.print(f"[blue]Loading mapping results from:[/blue] {filepath}")

    with open(filepath, "r") as f:
        data = json.load(f)

    console.print(f"[green]✓[/green] Loaded mapping results with {len(data['matching_results'])} GT objects")
    return data


def parse_functional_triplets(filepath: str, confidence_threshold: float = 0.0) -> list[dict]:
    """Parse functional triplets from JSON file and filter by confidence threshold

    Args:
        filepath: Path to the JSON file containing functional triplets
        confidence_threshold: Minimum confidence score for a triplet to be included (default: 0.0)

    Returns:
        list of triplets with confidence >= threshold
    """
    console.print(f"[blue]Loading functional triplets from:[/blue] {filepath}")

    with open(filepath, "r") as f:
        data = json.load(f)

    triplets = []
    filtered_count = 0
    for relation in data["relations"]:
        confidence = relation["confidence"]
        if confidence >= confidence_threshold:
            triplets.append(
                {
                    "first_node_label": relation["first_node_label"],
                    "first_node_idx": relation["first_node_index"],
                    "interaction": relation["interaction"],
                    "second_node_label": relation["second_node_label"],
                    "second_node_idx": relation["second_node_index"],
                    "confidence": confidence,
                }
            )
        else:
            filtered_count += 1

    console.print(f"[green]✓[/green] Loaded {len(triplets)} functional triplets from JSON")
    if filtered_count > 0:
        console.print(
            f"[yellow]![/yellow] Filtered out {filtered_count} triplets with confidence < {confidence_threshold}"
        )
    return triplets


def build_gt_to_detected_mapping(mapping_results: list[dict]) -> dict[int, list[int]]:
    """Build mapping from GT labels to detected object IDs for matched objects"""
    gt_to_detected = defaultdict(list)

    for gt_idx, result in enumerate(mapping_results):
        if result["matched"]:
            for obj_info in result["candidate_detections"]:
                if obj_info["semantic_matched"]:
                    gt_to_detected[gt_idx].append(obj_info["object_index"])

    return gt_to_detected


def semantic_match_interaction(
    triplet_idx: int,
    gt_interactions: str,
    pred_interaction_embeddings: np.ndarray,
    all_interactions: list[str],
    all_interaction_embeddings: np.ndarray,
    topk: int = 3,
) -> tuple[bool, list[str]]:
    """Check if predicted interaction matches any GT interaction semantically using pre-computed embeddings"""

    # fmt: off
    # Get pre-computed embedding for predicted interaction
    pred_embedding = pred_interaction_embeddings[(triplet_idx):(triplet_idx + 1)]
    # fmt: on

    # Calculate cosine similarities with all interactions
    similarities = np.dot(pred_embedding, all_interaction_embeddings.T)[0]

    # Get top-k indices and labels
    topk_indices = np.argsort(similarities)[-topk:][::-1]
    topk_labels = [all_interactions[idx] for idx in topk_indices]

    return gt_interactions in topk_labels, topk_labels


def display_triplet_matching_details(triplet_infos: list[dict], console):
    """Display detailed triplet matching information"""
    content_lines = []

    for i, info in enumerate(triplet_infos):
        gt_connection = info["gt_connection"]
        matched = info["matched"]
        candidate_triplets = info["candidate_triplets"]

        # Color code based on match status
        if matched:
            status_color = "green"
            status_icon = "✅"
        else:
            status_color = "red"
            status_icon = "❌"

        # Header for each GT connection
        first_node = gt_connection["first_node_label"]
        first_node_idx = gt_connection["first_node_idx"]
        interaction = gt_connection["interaction"]
        second_node = gt_connection["second_node_label"]
        second_node_idx = gt_connection["second_node_idx"]

        content_lines.append(
            f"[bold]{status_icon} GT Connection #{i:02d}[/bold] [{status_color}]{first_node} ({first_node_idx}) - {interaction} - {second_node} ({second_node_idx})[/{status_color}]"
        )

        if not candidate_triplets:
            reason = info["reason"]
            content_lines.append(f"  [dim]{reason}[/dim]")
        else:
            content_lines.append(f"  [cyan]Found {len(candidate_triplets)} candidate triplet(s):[/cyan]")

            for j, candidate in enumerate(candidate_triplets):
                triplet = candidate["triplet"]
                similarity = candidate["similarity"]
                semantic_matched = candidate["semantic_matched"]
                is_final_match = candidate["matched"]

                triplet_str = f"{triplet['first_node_label']} ({triplet['first_node_idx']}) - {triplet['interaction']} - {triplet['second_node_label']} ({triplet['second_node_idx']})"

                if is_final_match:
                    content_lines.append(
                        f"    🎯 #{j} Sim:{similarity:.3f} | {triplet_str} [green](FINAL MATCH)[/green]"
                    )
                elif semantic_matched:
                    content_lines.append(
                        f"    ✓  #{j} Sim:{similarity:.3f} | {triplet_str} [yellow](semantic match, not selected)[/yellow]"
                    )
                else:
                    content_lines.append(
                        f"    [dim]   #{j} Sim:{similarity:.3f} | {triplet_str}[/dim] [red](semantic mismatch)[/red]"
                    )

        if i < len(triplet_infos) - 1:
            content_lines.append("")

    content = "\n".join(content_lines)
    console.print(Panel(content, title="🔗 Detailed Triplet Matching Results", border_style="cyan", padding=(1, 2)))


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


def evaluate_triplets(args):
    # Resolve paths
    exp_folder = Path(args.exp_folder)
    objects_path = exp_folder / "object_scene_graph" / "frame_final_objects.pkl.gz"
    triplets_path = exp_folder / "functional" / "functional_relations.json"
    mapping_result_path = exp_folder / "evaluation" / args.mapping_result

    metadata = load_scene_metadata(exp_folder)

    # Create ground truth loader from metadata
    gt_loader = create_gt_loader(dataset_type=metadata["dataset_type"], metadata=metadata)

    # Load ground truth data
    gt_objects = gt_loader.get_objects()
    gt_relations = gt_loader.get_relations()
    all_interactions = gt_loader.get_all_interactions()

    # Load mapping results
    console.print(f"[blue]Loading mapping results from:[/blue] {mapping_result_path}")
    with open(mapping_result_path, "r") as f:
        mapping_data = json.load(f)

    # Validate topk parameter
    mapping_topk = mapping_data["input_parameters"]["topk"]
    if mapping_topk != args.topk:
        raise ValueError(
            f"Top-k mismatch: mapping results use top-{mapping_topk} but evaluation uses top-{args.topk}. "
            f"Please ensure both use the same top-k value."
        )

    mapping_results = mapping_data["matching_results"]

    assert len(mapping_results) == len(gt_objects), "Mapping results length does not match GT objects length"

    # Load functional triplets
    predicted_triplets = parse_functional_triplets(str(triplets_path), args.confidence_threshold)

    # Build GT to detected object ID mapping
    gt_to_detected = build_gt_to_detected_mapping(mapping_results)

    # Initialize encoder based on user selection
    if args.encoder == "bert":
        console.print("[cyan]Using BERT encoder (bert-base-uncased)[/cyan]")
        tokenizer_bert = BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
        model_bert = BertModel.from_pretrained("bert-base-uncased", local_files_only=True)
        # ``from_pretrained`` returns a module in training mode.  Functional
        # relation matching is an evaluation-only operation, so leaving BERT
        # in training mode makes its dropout layers change Recall@K between
        # identical runs.  Explicit evaluation mode is required for a fair,
        # reproducible comparison.
        model_bert.eval()
        encode_fn = lambda texts: encode_texts_with_bert(texts, tokenizer_bert, model_bert)
    elif args.encoder == "sentence_transformer":
        console.print("[cyan]Using SentenceTransformer encoder (all-MiniLM-L6-v2)[/cyan]")
        model_st = SentenceTransformer("all-MiniLM-L6-v2")
        model_st.eval()
        encode_fn = lambda texts: encode_texts_with_sentence_transformer(texts, model_st)
    else:
        raise ValueError(f"Unknown encoder type: {args.encoder}. Must be 'bert' or 'sentence_transformer'")

    # Precompute embeddings for all interactions of the dataset. It is universal for all scenes.
    try:
        console.print("[cyan]Attempting to load pre-computed functional relation embeddings...[/cyan]")
        all_interaction_embeddings = gt_loader.load_all_interactions_embeddings()
    except NotImplementedError:
        console.print("[yellow]Warning:[/yellow] Pre-computed embeddings not available, computing on-the-fly.")
        console.print(f"[blue]Computing {args.encoder} embeddings for {len(all_interactions)} interactions...[/blue]")
        all_interaction_embeddings = encode_fn(all_interactions)

    # Precompute embeddings for predicted interactions
    console.print(
        f"[blue]Computing {args.encoder} embeddings for {len(predicted_triplets)} predicted interactions...[/blue]"
    )
    if predicted_triplets:
        pred_interaction_embeddings = encode_fn(
            [triplet["interaction"] for triplet in predicted_triplets]
        )
    else:
        # No candidate can be matched below.  Keep a correctly shaped empty
        # matrix instead of passing an empty batch to Hugging Face tokenizers,
        # which raises before the legitimate zero-recall result is written.
        embedding_dim = int(all_interaction_embeddings.shape[1])
        pred_interaction_embeddings = np.empty((0, embedding_dim), dtype=np.float32)

    # Precompute GT interaction embeddings existing in the current scene. It is a subset of all_interactions.
    console.print(f"[blue]Computing {args.encoder} embeddings for {len(gt_relations)} GT interactions...[/blue]")
    gt_interaction_embeddings = encode_fn([rel.relation for rel in gt_relations])

    # Initialize counters
    num_correct_connections = 0
    num_node_matched = 0
    num_total_connections = len(gt_relations)

    matched_triplets = set()
    triplet_matching_infos = []

    console.print("[cyan]Evaluating functional triplet recall...[/cyan]")

    for gt_idx, gt_relation in track(enumerate(gt_relations), description="Processing GT connections"):
        gt_first_node_idx = gt_relation.first_node_index
        gt_second_node_idx = gt_relation.second_node_index

        detected_first_node_indices = gt_to_detected[gt_first_node_idx]
        detected_second_node_indices = gt_to_detected[gt_second_node_idx]

        # Initialize triplet matching info
        triplet_matching_info = {
            "gt_connection": {
                "first_node_label": gt_relation.first_node_label,
                "first_node_idx": gt_first_node_idx,
                "interaction": gt_relation.relation,
                "second_node_label": gt_relation.second_node_label,
                "second_node_idx": gt_second_node_idx,
            },
            "matched": False,
            "reason": "",  # Reason for no match if applicable
            "candidate_triplets": [],
        }

        if not detected_first_node_indices or not detected_second_node_indices:
            if not detected_first_node_indices:
                triplet_matching_info["reason"] += "First node not detected. "
            if not detected_second_node_indices:
                triplet_matching_info["reason"] += "Second node not detected. "
            triplet_matching_infos.append(triplet_matching_info)
            continue

        # Both nodes are matched
        num_node_matched += 1

        # Find candidate triplets that connect these two objects
        for triplet_idx, triplet in enumerate(predicted_triplets):
            if args.exclusive_matching and triplet_idx in matched_triplets:
                continue

            # Check if this triplet connects the matched objects (detection is in the list)
            if (triplet["first_node_idx"] in detected_first_node_indices) and (
                triplet["second_node_idx"] in detected_second_node_indices
            ):
                # Semantic matching of interaction using pre-computed embeddings
                is_match, topk_labels = semantic_match_interaction(
                    triplet_idx=triplet_idx,
                    gt_interactions=gt_relation.relation,
                    pred_interaction_embeddings=pred_interaction_embeddings,
                    all_interactions=all_interactions,
                    all_interaction_embeddings=all_interaction_embeddings,
                    topk=args.topk,
                )

                candidate_info = {
                    "triplet": triplet,
                    "triplet_index": triplet_idx,
                    "similarity": float(
                        np.dot(pred_interaction_embeddings[triplet_idx], gt_interaction_embeddings[gt_idx])
                    ),
                    "semantic_matched": is_match,
                    "matched": False,
                }

                triplet_matching_info["candidate_triplets"].append(candidate_info)

        # Sort candidates by similarity
        if triplet_matching_info["candidate_triplets"]:
            triplet_matching_info["candidate_triplets"].sort(
                key=lambda x: (x["semantic_matched"], x["similarity"]), reverse=True
            )

            # Check if best candidate is a semantic match
            if triplet_matching_info["candidate_triplets"][0]["semantic_matched"]:
                triplet_matching_info["matched"] = True
                triplet_matching_info["candidate_triplets"][0]["matched"] = True

                # Mark triplet as matched to avoid double counting
                triplet_idx = triplet_matching_info["candidate_triplets"][0]["triplet_index"]
                matched_triplets.add(triplet_idx)

                num_correct_connections += 1
            else:
                triplet_matching_info["reason"] += "No semantic match in candidate triplets"
        else:
            triplet_matching_info["reason"] += "No candidate triplets with matching first_node/second_node pair"

        triplet_matching_infos.append(triplet_matching_info)

    # Display detailed matching information
    display_triplet_matching_details(triplet_matching_infos, console)

    # Print results
    console.print()

    # Create results table
    table = Table(title="🔗 Functional Triplet Evaluation Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green", justify="center")
    table.add_column("Percentage", style="yellow", justify="center")

    connection_recall = num_correct_connections / num_total_connections if num_total_connections > 0 else 0
    connection_precision = len(matched_triplets) / len(predicted_triplets) if len(predicted_triplets) > 0 else 0
    node_association_rate = num_node_matched / num_total_connections if num_total_connections > 0 else 0
    edge_prediction_rate = num_correct_connections / num_node_matched if num_node_matched > 0 else 0

    table.add_row(
        "Functional Connection Recall", f"{num_correct_connections}/{num_total_connections}", f"{connection_recall:.2%}"
    )
    table.add_row(
        "Functional Connection Precision",
        f"{len(matched_triplets)}/{len(predicted_triplets)}",
        f"{connection_precision:.2%}",
    )
    table.add_row(
        "Node Association Rate", f"{num_node_matched}/{num_total_connections}", f"{node_association_rate:.2%}"
    )
    table.add_row(
        "Edge Prediction Rate", f"{num_correct_connections}/{num_node_matched}", f"{edge_prediction_rate:.2%}"
    )

    console.print(table)

    # Additional info panel
    info_text = f"Dataset: [yellow]{metadata['dataset_type']}[/yellow]\n"
    info_text += f"Encoder: [yellow]{args.encoder}[/yellow]\n"
    info_text += f"Top-k: [yellow]{args.topk}[/yellow]\n"
    info_text += f"Confidence Threshold: [yellow]{args.confidence_threshold}[/yellow]\n"
    info_text += f"Matched Triplets: [green]{len(matched_triplets)}[/green]/[blue]{len(predicted_triplets)}[/blue]\n"
    info_text += f"GT Objects with Matches: [green]{len([v for v in gt_to_detected.values() if v])}[/green]\n"
    info_text += f"Exclusive Matching: [yellow]{args.exclusive_matching}[/yellow]\n"

    console.print(Panel(info_text, title="📊 Configuration & Statistics", border_style="blue"))

    # Save results if requested
    if args.save_result:
        # Prepare evaluation results
        eval_results = {
            "input_parameters": {
                "dataset": metadata["dataset_type"],
                "scene": metadata["scene"],
                "exp_folder": exp_folder.absolute().resolve().as_posix(),
                "mapping_results": mapping_result_path.absolute().resolve().as_posix(),
                "triplets_file": triplets_path.name,
                "objects_list": str(objects_path),
                "exclusive_matching": args.exclusive_matching,
                "topk": args.topk,
                "confidence_threshold": args.confidence_threshold,
                "encoder": args.encoder,
                "encoder_evaluation_mode": True,
                "timestamp": datetime.now().isoformat(),
            },
            "evaluation_metrics": {
                "num_correct_connections": num_correct_connections,
                "num_correct_predicted_triplets": len(matched_triplets),
                "num_node_matched": num_node_matched,
                "num_total_connections": num_total_connections,
                "num_predicted_triplets": len(predicted_triplets),
                "node_association_rate": node_association_rate,
                "edge_prediction_rate": edge_prediction_rate,
                "connection_recall": connection_recall,
                "connection_precision": connection_precision,
            },
            "triplet_matching_results": triplet_matching_infos,
        }

        # Save to JSON file
        exclusive_suffix = "_exclusive" if args.exclusive_matching else ""
        confidence_suffix = f"_conf_{args.confidence_threshold}" if args.confidence_threshold > 0.0 else ""
        confidence_suffix = confidence_suffix.replace(".", "_")
        encoder_suffix = f"_{args.encoder}" if args.encoder != "bert" else ""
        result_file = (
            exp_folder
            / "evaluation"
            / f"eval_triplets_result_top_{args.topk}{exclusive_suffix}{confidence_suffix}{encoder_suffix}.json"
        )
        with open(result_file, "w") as f:
            json.dump(eval_results, f, indent=2)

        console.print(f"[green]✓[/green] Triplet evaluation results saved to: {result_file}")

        # Launch debug visualizer
    if args.visualize:
        console.print("\n[cyan]Launching debug visualizer...[/cyan]")
        from visualize_side_by_side import EvaluationDebugVisualizer

        # Load scene point cloud
        scene_pointcloud = gt_loader.get_scene_pointcloud()

        # Load detected objects
        detected_objects = load_serialized_objects(str(objects_path))

        visualizer = EvaluationDebugVisualizer()
        visualizer.load_evaluation_data(
            scene_pointcloud,
            gt_objects,
            detected_objects,
            matching_infos=mapping_results,
            gt_relations=gt_relations,
            detected_relations=predicted_triplets,
            triplet_matching_infos=triplet_matching_infos,
        )
        visualizer.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate functional triplet recall")

    parser.add_argument(
        "--exp-folder",
        type=str,
        required=True,
        help="Path to experiment log root folder (must contain metadata.json written by the pipeline)",
    )
    parser.add_argument(
        "--mapping-result",
        type=str,
        required=True,
        help="Name of the mapping evaluation result JSON file",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Top-k for recall calculation",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum confidence threshold for predicted triplets (default: 0.5, only triplets with confidence >= 0.5 are considered)",
    )
    parser.add_argument(
        "--exclusive-matching",
        default=False,
        action="store_true",
        help="Each detected relation can only match to one ground truth relation",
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
    parser.add_argument(
        "--encoder",
        type=str,
        default="bert",
        choices=["bert", "sentence_transformer"],
        help="Text encoder to use for semantic matching (default: bert)",
    )

    args = parser.parse_args()

    evaluate_triplets(args)
