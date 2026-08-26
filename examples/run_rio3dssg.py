"""Run object--part mapping on one RIO/3DSSG scan."""

from __future__ import annotations

import argparse
from funfact.dataset_loaders import Rio3DSSGDatasetLoader
from funfact.pipeline import FunFactPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Processed 3DSSG dataset directory")
    parser.add_argument("--scene", required=True, help="RIO10 scan id")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--width", type=int, default=540)
    parser.add_argument("--config", default=None)
    parser.add_argument("--load-response-cache-log-dir", default=None)
    args = parser.parse_args()

    loader = Rio3DSSGDatasetLoader(
        dataset_path=args.dataset_root,
        scene_name=args.scene,
        desired_height=args.height,
        desired_width=args.width,
        stride=args.stride,
        max_frames=args.max_frames,
    )
    pipeline = FunFactPipeline(
        experiment_name=f"rio10_{args.scene}",
        dataset_loader=loader,
        config_path=args.config,
        load_response_cache_log_dir=args.load_response_cache_log_dir,
    )
    pipeline.construct()


if __name__ == "__main__":
    main()
