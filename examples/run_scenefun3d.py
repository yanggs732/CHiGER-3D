import argparse
import logging

from rich.logging import RichHandler

from funfact.dataset_loaders import SceneFun3DDatasetLoader
from funfact.pipeline import FunFactPipeline


def setup_logging(level: int = logging.INFO) -> None:
    package_logger = logging.getLogger("funfact")
    package_logger.setLevel(level)
    package_logger.addHandler(RichHandler(omit_repeated_times=False, keywords=["Functional Parts"]))
    package_logger.propagate = False


def run_scene(
    dataset_root: str,
    scene_name: str,
    video_name: str,
    load_response_cache_log_dir: str | None = None,
    config_path: str | None = None,
) -> None:
    dataset_loader = SceneFun3DDatasetLoader(dataset_root=dataset_root, scene_name=scene_name, video_name=video_name)

    experiment_name = f"{scene_name.replace('/', '_')}_{video_name}"
    pipeline = FunFactPipeline(
        experiment_name=experiment_name,
        dataset_loader=dataset_loader,
        config_path=config_path,
        load_response_cache_log_dir=load_response_cache_log_dir,
    )
    pipeline.construct()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FunFact pipeline on a SceneFun3D scene.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        required=True,
        help="Path to the SceneFun3D dataset root directory (e.g. /path/to/SceneFun3D_Graph).",
    )
    parser.add_argument(
        "--scene",
        type=str,
        required=True,
        help="Scene name including the split, e.g. 'dev/420683' or 'test/421380'.",
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Video name to process within the specified scene, e.g. '42445135'.",
    )
    parser.add_argument(
        "--load-response-cache-log-dir",
        type=str,
        default=None,
        help="Optional path to a previous experiment log folder whose cached VLM responses "
        "should be reused instead of querying the model.",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional FunFact YAML configuration.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_scene(
        args.dataset_root,
        args.scene,
        args.video,
        load_response_cache_log_dir=args.load_response_cache_log_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
