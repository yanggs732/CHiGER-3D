"""Infer a training-free 3D semantic relation scene graph from a FunFact object map."""

from __future__ import annotations

import argparse
import logging

from funfact.relation_inference import RelationInferenceEngine, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FunFact run directory or frame_final_objects.pkl.gz")
    parser.add_argument("--output", required=True, help="Output directory for scene graph artifacts")
    parser.add_argument("--config", default="configs/relation_inference.yaml")
    parser.add_argument("--scene-id", default=None)
    parser.add_argument(
        "--visual-root",
        default=None,
        help="Optional semantic dataset/run directory containing multi-view .npz frames",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run geometry only; never call an external model")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    config = load_config(args.config)
    result = RelationInferenceEngine(config).run(
        args.input,
        args.output,
        scene_id=args.scene_id,
        dry_run=True if args.dry_run else None,
        visual_root=args.visual_root,
    )
    print(f"Wrote scene graph: {result['paths']['scene_graph']}")
    print(f"Wrote triplets: {result['paths']['triplets']}")
    if "debug" in result["paths"]:
        print(f"Wrote debug report: {result['paths']['debug']}")


if __name__ == "__main__":
    main()
