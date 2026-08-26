"""Train and evaluate the camera-aware referring field."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/open_vocab_segmentation.yaml"))
    parser.add_argument("--scenes", nargs="*", help="Optional subset of configured scene names")
    parser.add_argument("--force", action="store_true", help="Overwrite existing field/metric outputs")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--seed",
        type=int,
        help="Override the configured seed and store outputs in scene/seed_<N>",
    )
    return parser.parse_args()


def run(command: list[str], *, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"command": command}, ensure_ascii=False) + "\n")
        handle.flush()
        subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = Path(config["experiment"]["dataset_root"])
    output_root = Path(config["experiment"]["output_root"])
    training = config["training"]
    seed = int(training["seed"] if args.seed is None else args.seed)
    evaluation = config["evaluation"]
    selected = args.scenes or list(config["scenes"])
    unknown = sorted(set(selected) - set(config["scenes"]))
    if unknown:
        raise ValueError(f"Unknown configured scenes: {unknown}")

    command_log = output_root / "commands.jsonl"
    for scene_name in selected:
        scene_config = config["scenes"][scene_name]
        scene_root = root / scene_name
        rgb_checkpoint = Path(scene_config["checkpoint"])
        scene_output = output_root / scene_name
        if args.seed is not None:
            scene_output = scene_output / f"seed_{seed}"
        field_checkpoint = scene_output / f"field_{int(training['iterations'])}.pt"
        metrics_path = scene_output / f"metrics_{int(training['iterations'])}.json"
        if not rgb_checkpoint.exists():
            raise FileNotFoundError(rgb_checkpoint)

        if args.force or not field_checkpoint.exists():
            train_command = [
                sys.executable,
                "scripts/train_ref_lerf_field.py",
                "--scene", str(scene_root),
                "--rgb-checkpoint", str(rgb_checkpoint),
                "--output", str(field_checkpoint),
                "--iterations", str(training["iterations"]),
                "--learning-rate", str(training["learning_rate"]),
                "--semantic-dim", str(training["semantic_dim"]),
                "--render-width", str(training["render_width"]),
                "--lambda-align", str(training["lambda_align"]),
                "--camera-residual-weight", str(training.get("camera_residual_weight", 1.0)),
                "--dice-weight", str(training["dice_weight"]),
                "--max-positive-weight", str(training["max_positive_weight"]),
                "--absent-channel-weight", str(training["absent_channel_weight"]),
                "--minimum-pair-overlap", str(training["minimum_pair_overlap"]),
                "--max-pair-neighbors", str(training["max_pair_neighbors"]),
                "--seed", str(seed),
                "--save-every", str(training["iterations"]),
                "--log-every", str(training.get("log_every", 250)),
                "--device", args.device,
            ]
            if not bool(training.get("camera_conditioning", True)):
                train_command.append("--no-camera-conditioning")
            run(train_command, log_path=command_log)

        if args.force or not metrics_path.exists():
            evaluate_command = [
                sys.executable,
                "scripts/evaluate_ref_lerf_field.py",
                "--scene", str(scene_root),
                "--rgb-checkpoint", str(rgb_checkpoint),
                "--field-checkpoint", str(field_checkpoint),
                "--output", str(metrics_path),
                "--clip-model", str(evaluation["clip_model"]),
                "--prototype-reduction", str(evaluation["prototype_reduction"]),
                "--threshold", str(evaluation["threshold"]),
                "--device", args.device,
            ]
            lexical_weight = float(evaluation.get("lexical_score_weight", 0.0))
            if lexical_weight > 0:
                evaluate_command.extend(["--lexical-score-weight", str(lexical_weight)])
            if args.save_masks:
                evaluate_command.append("--save-masks")
            run(evaluate_command, log_path=command_log)


if __name__ == "__main__":
    main()
