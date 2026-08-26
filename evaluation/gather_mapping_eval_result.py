import argparse
import json
from pathlib import Path

import pandas as pd
from natsort import natsorted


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
        "total_objects": metrics["num_total_object"],
        "matched_objects": metrics["num_correct_object"],
        "total_functional": metrics["num_total_functional"],
        "matched_functional": metrics["num_correct_functional"],
        "object_recall": metrics["object_recall"],
        "functional_recall": metrics["functional_elements_recall"],
        "overall_recall": metrics["overall_recall"],
        "topk": input_params["topk"],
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
                "Total_Objects": metrics["total_objects"],
                "Matched_Objects": metrics["matched_objects"],
                "Total_Functional": metrics["total_functional"],
                "Matched_Functional": metrics["matched_functional"],
                f"Top-{topk}_Object_Recall": round(metrics["object_recall"], 3),
                f"Top-{topk}_Functional_Recall": round(metrics["functional_recall"], 3),
                f"Top-{topk}_Overall_Recall": round(metrics["overall_recall"], 3),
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
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 120)

    # Calculate summary statistics
    total_objects = df["Total_Objects"].sum()
    total_matched_objects = df["Matched_Objects"].sum()
    total_functional = df["Total_Functional"].sum()
    total_matched_functional = df["Matched_Functional"].sum()

    overall_object_recall = total_matched_objects / total_objects if total_objects > 0 else 0
    overall_functional_recall = total_matched_functional / total_functional if total_functional > 0 else 0
    overall_recall = (
        (total_matched_objects + total_matched_functional) / (total_objects + total_functional)
        if (total_objects + total_functional) > 0
        else 0
    )

    # Add summary row to DataFrame
    summary_data = {
        "Experiment": "TOTAL/AVERAGE",
        "Total_Objects": total_objects,
        "Matched_Objects": total_matched_objects,
        "Total_Functional": total_functional,
        "Matched_Functional": total_matched_functional,
        f"Top-{topk}_Object_Recall": round(overall_object_recall, 3),
        f"Top-{topk}_Functional_Recall": round(overall_functional_recall, 3),
        f"Top-{topk}_Overall_Recall": round(overall_recall, 3),
    }

    # Concatenate original data with summary row
    summary_df = pd.DataFrame([summary_data])
    combined_df = pd.concat([df, summary_df], ignore_index=True)

    # Print the combined table
    print(combined_df.to_string(index=False))

    print("\nOverall Statistics:")
    print(f"  Overall Object Recall: {overall_object_recall:.3f} ({total_matched_objects}/{total_objects})")
    print(
        f"  Overall Functional Recall: {overall_functional_recall:.3f} ({total_matched_functional}/{total_functional})"
    )

    print("\n" + "=" * 60)
    print("GOOGLE SHEETS FORMAT (Copy the lines below)")
    print("=" * 60)

    # Print CSV format (comma-separated)
    print(combined_df.to_csv(index=False, float_format="%.3f"))


def print_google_sheets_format(results: list[tuple[str, dict]]):
    """Print results in a format easy to copy to Google Sheets using pandas"""
    if not results:
        return

    # Get topk value from first result
    first_metrics = extract_metrics(results[0][1])
    topk = first_metrics["topk"]

    # Prepare data for DataFrame
    data = []
    for folder_name, eval_data in results:
        metrics = extract_metrics(eval_data)

        row = {
            "Experiment": folder_name,
            "Total_Objects": metrics["total_objects"],
            "Matched_Objects": metrics["matched_objects"],
            "Total_Functional": metrics["total_functional"],
            "Matched_Functional": metrics["matched_functional"],
            f"Top-{topk}_Object_Recall": round(metrics["object_recall"], 3),
            f"Top-{topk}_Functional_Recall": round(metrics["functional_recall"], 3),
            f"Top-{topk}_Overall_Recall": round(metrics["overall_recall"], 3),
        }
        data.append(row)

    # Create DataFrame
    df = pd.DataFrame(data)

    print("\n" + "=" * 60)
    print("GOOGLE SHEETS FORMAT (Copy the lines below)")
    print("=" * 60)

    # Print CSV format (comma-separated)
    print(df.to_csv(index=False, float_format="%.3f"))


def main():
    parser = argparse.ArgumentParser(description="Gather evaluation results from all log folders")
    parser.add_argument(
        "--eval-folder",
        required=True,
        help="Path to the evaluation folder",
    )
    parser.add_argument(
        "--eval-json-name",
        required=True,
        help="Name of the evaluation JSON file (e.g., eval_mapping_result_top_3.json)",
    )

    args = parser.parse_args()

    eval_folder = Path(args.eval_folder)

    print(f"Gathering evaluation results from: {eval_folder}")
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
