import argparse
import json
from pathlib import Path

import pandas as pd
from natsort import natsorted
from rich import print as rprint


def load_evaluation_json(json_path: Path) -> dict:
    """Load and parse the evaluation JSON file"""
    with open(json_path, "r") as f:
        return json.load(f)


def gather_evaluation_results(eval_folder: Path, eval_json_name: str) -> list[tuple[str, dict]]:
    """Gather evaluation results from all log folders.

    Args:
        eval_folder: Path to evaluation folder
        eval_json_name: Name of evaluation JSON file

    Returns:
        list of tuples containing (folder_name, evaluation_data)
    """
    results = []

    if not eval_folder.exists():
        print(f"Evaluation folder not found: {eval_folder}")
        return results

    for log_folder in natsorted(eval_folder.iterdir()):
        if not log_folder.is_dir():
            continue

        json_path = log_folder / "evaluation" / eval_json_name

        if json_path.exists():
            folder_name = log_folder.name
            eval_data = load_evaluation_json(json_path)
            results.append((folder_name, eval_data))
        else:
            folder_name = log_folder.name
            results.append((folder_name, None))
            print(f"✗ Missing JSON: {folder_name}")

    return results


def extract_metrics(eval_data: dict) -> dict:
    """Extract relevant metrics from evaluation data.

    Raises KeyError if required keys are missing from the evaluation data.
    """
    metrics = eval_data["evaluation_metrics"]
    input_params = eval_data["input_parameters"]

    return {
        "total_connections": metrics["num_total_connections"],
        "correct_connections": metrics["num_correct_connections"],
        "correct_predicted_triplets": metrics["num_correct_predicted_triplets"],
        "node_matched": metrics["num_node_matched"],
        "predicted_triplets": metrics["num_predicted_triplets"],
        "connection_recall": metrics["connection_recall"],
        "connection_precision": metrics["connection_precision"],
        "node_association_rate": metrics["node_association_rate"],
        "edge_prediction_rate": metrics["edge_prediction_rate"],
        "topk": input_params["topk"],
        "exclusive_matching": input_params["exclusive_matching"],
    }


def print_table(results: list[tuple[str, dict]]):
    """Print results in a table format using pandas"""
    if not results:
        print("No results to display.")
        return

    # Get topk value from first result for column header
    first_metrics = extract_metrics(results[0][1])
    topk = first_metrics["topk"]

    # Prepare data for DataFrame
    data = []
    for folder_name, eval_data in results:
        if eval_data:
            metrics = extract_metrics(eval_data)

            row = {
                "Experiment": folder_name,
                "Total_Connections": metrics["total_connections"],
                "Predicted_Triplets": metrics["predicted_triplets"],
                "Correct_Connections": metrics["correct_connections"],
                "Correct_Pred_Triplets": metrics["correct_predicted_triplets"],
                "Node_Matched": metrics["node_matched"],
                f"Top-{topk}_Connection_Recall": round(metrics["connection_recall"], 3),
                f"Top-{topk}_Connection_Precision": round(metrics["connection_precision"], 3),
                f"Top-{topk}_Node_Association_Rate": round(metrics["node_association_rate"], 3),
                f"Top-{topk}_Edge_Prediction_Rate": round(metrics["edge_prediction_rate"], 3),
            }
            data.append(row)
        else:
            row = {
                "Experiment": folder_name,
            }
            data.append(row)

    # Create DataFrame
    df = pd.DataFrame(data)

    # Print header
    print("\n" + "=" * 120)
    print("TRIPLET EVALUATION RESULTS SUMMARY")
    print("=" * 120)

    # Calculate summary statistics
    total_connections = df["Total_Connections"].sum()
    total_predicted_triplets = df["Predicted_Triplets"].sum()
    total_correct_connections = df["Correct_Connections"].sum()
    total_correct_predicted_triplets = df["Correct_Pred_Triplets"].sum()
    total_node_matched = df["Node_Matched"].sum()

    overall_connection_recall = total_correct_connections / total_connections if total_connections > 0 else 0
    overall_connection_precision = (
        total_correct_predicted_triplets / total_predicted_triplets if total_predicted_triplets > 0 else 0
    )
    overall_node_association_rate = total_node_matched / total_connections if total_connections > 0 else 0
    overall_edge_prediction_rate = total_correct_connections / total_node_matched if total_node_matched > 0 else 0
    overall_connection_f1 = (
        2
        * overall_connection_precision
        * overall_connection_recall
        / (overall_connection_precision + overall_connection_recall)
        if (overall_connection_precision + overall_connection_recall) > 0
        else 0
    )

    # Add summary row to DataFrame
    summary_data = {
        "Experiment": "TOTAL/AVERAGE",
        "Total_Connections": total_connections,
        "Predicted_Triplets": total_predicted_triplets,
        "Correct_Connections": total_correct_connections,
        "Correct_Pred_Triplets": total_correct_predicted_triplets,
        "Node_Matched": total_node_matched,
        f"Top-{topk}_Connection_Recall": overall_connection_recall,
        f"Top-{topk}_Connection_Precision": overall_connection_precision,
        f"Top-{topk}_Node_Association_Rate": overall_node_association_rate,
        f"Top-{topk}_Edge_Prediction_Rate": overall_edge_prediction_rate,
    }

    # Concatenate original data with summary row
    summary_df = pd.DataFrame([summary_data])
    combined_df = pd.concat([df, summary_df], ignore_index=True)

    # Print the combined table
    print(combined_df.to_string(index=False))

    print("\nOverall Statistics:")
    print(
        f"  Overall Connection Recall: {overall_connection_recall:.3f} ({total_correct_connections}/{total_connections})"
    )
    print(
        f"  Overall Connection Precision: {overall_connection_precision:.3f} ({total_correct_predicted_triplets}/{total_predicted_triplets})"
    )
    print(f"  Overall Connection F1: {overall_connection_f1:.3f}")
    print(
        f"  Overall Node Association Rate: {overall_node_association_rate:.3f} ({total_node_matched}/{total_connections})"
    )
    print(
        f"  Overall Edge Prediction Rate: {overall_edge_prediction_rate:.3f} ({total_correct_connections}/{total_node_matched})"
    )

    # Warn when matching is not exclusive: predictions and ground truth matches
    # may not be one-to-one (one prediction can map to multiple ground truths).
    if first_metrics["exclusive_matching"] is False:
        rprint(
            "[yellow]:warning: Warning: exclusive_matching=False. One prediction may map to "
            "multiple ground truth annotations, so matched counts may differ.[/]"
        )
    print("\n" + "=" * 60)
    print("GOOGLE SHEETS FORMAT (Copy the lines below)")
    print("=" * 60)

    # Print CSV format (comma-separated)
    print(combined_df.to_csv(index=False, float_format="%.3f"))


def main():
    parser = argparse.ArgumentParser(description="Gather functional evaluation results from all log folders")
    parser.add_argument(
        "--eval-json-name",
        required=True,
        help="Name of the evaluation JSON file (e.g., eval_triplets_result_topk_5.json)",
    )
    parser.add_argument(
        "--eval-folder",
        required=True,
        help="Path to the evaluation folder",
    )

    args = parser.parse_args()

    eval_folder = Path(args.eval_folder)

    print(f"Gathering functional evaluation results from: {eval_folder}")
    print(f"Looking for JSON files named: {args.eval_json_name}")
    print("-" * 60)

    # Gather all results
    results = gather_evaluation_results(eval_folder, args.eval_json_name)

    if not results:
        print("No evaluation results found!")
        return

    print(f"\nFound {len(results)} evaluation results")

    # Print table format
    print_table(results)


if __name__ == "__main__":
    main()
