#!/usr/bin/env python3
"""Evaluate and aggregate ObjectsR@3/ObjectsR@10 over all completed runs.

The mapping evaluator already computes object, functional-element, and overall
recall.  This wrapper makes the object-only experiment reproducible across all
three datasets shipped with this repository.  It reuses completed mapping runs
and only invokes ``eval_mapping.py`` when a requested top-k result is missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

DATASET_ORDER = ("funthor", "fungraph3d", "scenefun3d")


def read_metadata(run: Path) -> dict | None:
    try:
        return json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_completed_mapping_run(run: Path) -> bool:
    return (run / "object_scene_graph/frame_final_objects.pkl.gz").exists()


def run_key(metadata: dict) -> tuple[str, str, str | None]:
    return metadata.get("dataset_type", "").lower(), metadata.get("scene", ""), metadata.get("video")


def discover_runs(output_root: Path) -> list[tuple[Path, dict]]:
    """Discover one completed mapping run per dataset scene/sequence.

    The stable links under ``table1_qwen`` are preferred for FunGraph3D and
    SceneFun3D.  FunThor runs live directly under the output root.  The key
    based de-duplication also prevents later semantic-field experiments for a
    scene from being counted a second time.
    """

    candidates: dict[tuple[str, str, str | None], tuple[int, Path, dict]] = {}

    def add_candidate(run: Path, priority: int) -> None:
        run = run.resolve()
        metadata = read_metadata(run)
        if metadata is None or not is_completed_mapping_run(run):
            return
        dataset_type = metadata.get("dataset_type", "").lower()
        if dataset_type not in DATASET_ORDER:
            return
        key = run_key(metadata)
        current = candidates.get(key)
        candidate = (priority, run, metadata)
        if current is None or (priority, run.name) < (current[0], current[1].name):
            candidates[key] = candidate

    stable_root = output_root / "table1_qwen"
    for dataset_type in ("fungraph3d", "scenefun3d"):
        for link in sorted((stable_root / dataset_type).iterdir()) if (stable_root / dataset_type).exists() else []:
            if link.is_dir():
                add_candidate(link, priority=0)

    for metadata_path in sorted(output_root.glob("*/metadata.json")):
        add_candidate(metadata_path.parent, priority=1)

    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            item[2].get("dataset_type", ""),
            item[2].get("scene", ""),
            item[2].get("video", ""),
        ),
    )
    return [(item[1], item[2]) for item in ordered]


def result_path(run: Path, topk: int, iou_threshold: float, protocol: str, category_aware: bool) -> Path:
    iou_suffix = f"_iou_{iou_threshold}".replace(".", "_")
    protocol_suffix = "_paper" if protocol == "paper" else ""
    category_suffix = "_category" if category_aware else ""
    return run / "evaluation" / f"eval_mapping_result_top_{topk}{iou_suffix}{protocol_suffix}{category_suffix}.json"


def ensure_evaluation(
    repo_root: Path,
    run: Path,
    topk: int,
    iou_threshold: float,
    protocol: str,
    category_aware: bool,
    evaluate_missing: bool,
) -> Path:
    path = result_path(run, topk, iou_threshold, protocol, category_aware)
    if path.exists():
        return path
    if not evaluate_missing:
        raise FileNotFoundError(f"Missing evaluation result: {path}")

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    command = [
        sys.executable,
        str(repo_root / "evaluation/eval_mapping.py"),
        "--exp-folder",
        str(run),
        "--topk",
        str(topk),
        "--protocol",
        protocol,
        "--iou-threshold",
        str(iou_threshold),
    ]
    if category_aware:
        command.append("--category-aware")
    command.append("--save-result")
    subprocess.run(command, cwd=repo_root, env=env, check=True)
    if not path.exists():
        raise RuntimeError(f"Evaluation completed but did not create {path}")
    return path


def load_object_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["evaluation_metrics"]
    return {
        "matched": int(metrics["num_correct_object"]),
        "total": int(metrics["num_total_object"]),
        "recall": float(metrics["object_recall"]),
    }


def aggregate(records: list[dict], topk: int) -> dict[str, dict]:
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"matched": 0, "total": 0, "scenes": 0})
    for record in records:
        metrics = record["metrics"][str(topk)]
        bucket = totals[record["dataset"]]
        bucket["matched"] += metrics["matched"]
        bucket["total"] += metrics["total"]
        bucket["scenes"] += 1

    all_matched = sum(item["matched"] for item in totals.values())
    all_total = sum(item["total"] for item in totals.values())
    totals["all"] = {"matched": all_matched, "total": all_total, "scenes": len(records)}
    for item in totals.values():
        item["recall"] = item["matched"] / item["total"] if item["total"] else 0.0
    return dict(totals)


def write_outputs(
    output_dir: Path,
    records: list[dict],
    aggregates: dict[str, dict],
    iou_threshold: float,
    protocol: str,
    category_aware: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "protocol": {
            "metric": "ObjectsR@K",
            "topk": [3, 10],
            "mapping_protocol": protocol,
            "geometry_metric": "axis-aligned 3D IoU",
            "iou_threshold": iou_threshold,
            "exclusive_matching": False,
            "candidate_selection": "first overlapping prediction in serialized order"
            if protocol == "paper"
            else "best semantic candidate among all overlapping predictions",
            "category_aware": category_aware,
            "funthor_ground_truth": "visible subset",
            "aggregation": "micro average over all ground-truth object nodes",
        },
        "datasets": aggregates,
        "scenes": records,
    }
    (output_dir / "objects_recall_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (output_dir / "objects_recall_by_scene.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dataset",
                "scene",
                "video",
                "total_objects",
                "matched_r3",
                "objects_r3",
                "matched_r10",
                "objects_r10",
                "run",
            ]
        )
        for record in records:
            r3 = record["metrics"]["3"]
            r10 = record["metrics"]["10"]
            writer.writerow(
                [
                    record["dataset"],
                    record["scene"],
                    record.get("video") or "",
                    r3["total"],
                    r3["matched"],
                    f"{r3['recall']:.6f}",
                    r10["matched"],
                    f"{r10['recall']:.6f}",
                    record["run"],
                ]
            )

    lines = [
        f"# ObjectsR@3 / ObjectsR@10 全数据集结果（{protocol} protocol）",
        "",
        f"评价协议：{protocol}，轴对齐 3D IoU 阈值 `{iou_threshold}`，非独占匹配；FunThor 使用 visible subset。",
        "对象 GT 只匹配预测物体，交互元素 GT 只匹配预测部件。"
        if category_aware
        else "对象与部件共享预测节点候选集合。",
        "论文协议按预测节点序列取第一个有正 IoU 的节点，再进行 CLIP Top-K 判断。"
        if protocol == "paper"
        else "旧协议会在所有重叠候选中选择语义得分最高者。",
        "总体结果按所有场景的真值对象数进行微平均。",
        "",
        "## 汇总",
        "",
        "| 数据集 | 场景/序列数 | ObjectsR@3 | ObjectsR@10 |",
        "|---|---:|---:|---:|",
    ]
    for dataset in (*DATASET_ORDER, "all"):
        r3 = aggregates[dataset]["r3"]
        r10 = aggregates[dataset]["r10"]
        lines.append(
            f"| {dataset} | {r3['scenes']} | {r3['matched']}/{r3['total']} ({r3['recall']:.2%}) | "
            f"{r10['matched']}/{r10['total']} ({r10['recall']:.2%}) |"
        )

    lines.extend(
        [
            "",
            "## 逐场景结果",
            "",
            "| 数据集 | 场景 | 视频 | ObjectsR@3 | ObjectsR@10 |",
            "|---|---|---|---:|---:|",
        ]
    )
    for record in records:
        r3 = record["metrics"]["3"]
        r10 = record["metrics"]["10"]
        lines.append(
            f"| {record['dataset']} | {record['scene']} | {record.get('video') or '-'} | "
            f"{r3['matched']}/{r3['total']} ({r3['recall']:.2%}) | "
            f"{r10['matched']}/{r10['total']} ({r10['recall']:.2%}) |"
        )
    (output_dir / "objects_recall_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and aggregate ObjectsR@3/R@10 over all completed datasets.")
    parser.add_argument("--output-root", type=Path, default=None, help="Experiment output root (default: repo/output).")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=None,
        help="Directory for aggregate files (default: output/objects_recall_all).",
    )
    parser.add_argument(
        "--protocol",
        choices=("legacy", "paper"),
        default="legacy",
        help="Mapping protocol to evaluate.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="Geometric threshold; defaults to 0.1 for legacy and 0.0 for paper protocol.",
    )
    parser.add_argument(
        "--category-aware",
        action="store_true",
        help="Match object GTs only to predicted objects and functional GTs only to predicted parts.",
    )
    parser.add_argument(
        "--no-evaluate-missing",
        action="store_true",
        help="Fail instead of invoking eval_mapping.py for a missing R@K file.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    output_root = (args.output_root or repo_root / "output").resolve()
    if args.iou_threshold is None:
        args.iou_threshold = 0.0 if args.protocol == "paper" else 0.1
    if args.protocol == "paper":
        default_summary_name = "objects_recall_paper_category" if args.category_aware else "objects_recall_paper"
    else:
        default_summary_name = "objects_recall_all"
    summary_dir = (args.summary_dir or output_root / default_summary_name).resolve()
    discovered = discover_runs(output_root)
    if not discovered:
        raise RuntimeError(f"No completed mapping runs found under {output_root}")

    records = []
    for run, metadata in discovered:
        record = {
            "dataset": metadata["dataset_type"].lower(),
            "scene": metadata["scene"],
            "video": metadata.get("video"),
            "run": str(run),
            "metrics": {},
        }
        for topk in (3, 10):
            path = ensure_evaluation(
                repo_root,
                run,
                topk,
                args.iou_threshold,
                args.protocol,
                args.category_aware,
                evaluate_missing=not args.no_evaluate_missing,
            )
            record["metrics"][str(topk)] = load_object_metrics(path)
        records.append(record)

    dataset_aggregates = {
        dataset: {
            "r3": aggregate(records, 3).get(dataset, {"matched": 0, "total": 0, "scenes": 0, "recall": 0.0}),
            "r10": aggregate(records, 10).get(dataset, {"matched": 0, "total": 0, "scenes": 0, "recall": 0.0}),
        }
        for dataset in (*DATASET_ORDER, "all")
    }
    write_outputs(summary_dir, records, dataset_aggregates, args.iou_threshold, args.protocol, args.category_aware)

    print(f"Discovered {len(records)} completed mapping runs")
    for dataset in (*DATASET_ORDER, "all"):
        r3 = dataset_aggregates[dataset]["r3"]
        r10 = dataset_aggregates[dataset]["r10"]
        print(
            f"{dataset:12s} scenes={r3['scenes']:2d} "
            f"ObjectsR@3={r3['matched']}/{r3['total']} ({r3['recall']:.2%}) "
            f"ObjectsR@10={r10['matched']}/{r10['total']} ({r10['recall']:.2%})"
        )
    print(f"Wrote summary files to {summary_dir}")


if __name__ == "__main__":
    main()
