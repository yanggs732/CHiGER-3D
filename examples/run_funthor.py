import argparse
import logging
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from rich.logging import RichHandler

from funfact.dataset_loaders import FunThorDatasetLoader
from funfact.pipeline import FunFactPipeline

HF_DATASET_REPO = "leggedrobotics/funthor-dataset"
VALID_SCENES = [
    "FloorPlan1_physics",
    "FloorPlan5_physics",
    "FloorPlan12_physics",
    "FloorPlan202_physics",
    "FloorPlan205_physics",
    "FloorPlan206_physics",
    "FloorPlan311_physics",
    "FloorPlan313_physics",
    "FloorPlan321_physics",
    "FloorPlan401_physics",
    "FloorPlan405_physics",
    "FloorPlan422_physics",
]


def setup_logging(level: int = logging.INFO) -> None:
    package_logger = logging.getLogger("funfact")
    package_logger.setLevel(level)
    package_logger.addHandler(RichHandler(omit_repeated_times=False, keywords=["Functional Parts"]))
    package_logger.propagate = False


def download_scene(scene_name: str) -> str:
    repo_files = HfApi().list_repo_files(HF_DATASET_REPO, repo_type="dataset")
    root_files = [f for f in repo_files if "/" not in f]

    return snapshot_download(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        allow_patterns=[f"{scene_name}/*", *root_files],
    )


def run_scene(
    scene_name: str,
    load_response_cache_log_dir: str | None = None,
    dataset_root: str | None = None,
    config_path: str | None = None,
) -> None:
    if dataset_root is None:
        dataset_root = download_scene(scene_name)

    dataset_loader = FunThorDatasetLoader(dataset_path=dataset_root, scene_name=scene_name)

    pipeline = FunFactPipeline(
        experiment_name=scene_name,
        dataset_loader=dataset_loader,
        config_path=config_path,
        load_response_cache_log_dir=load_response_cache_log_dir,
    )
    pipeline.construct()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FunFact pipeline on a FunThor scene.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local FunThor dataset root. If omitted, the scene is downloaded from Hugging Face.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        required=True,
        choices=VALID_SCENES,
        help="Name of the FunThor scene to process.",
    )
    parser.add_argument(
        "--load-response-cache-log-dir",
        type=str,
        default=None,
        help="Optional path to a previous experiment log folder whose cached VLM responses "
        "(api_requests_response_step) should be reused instead of querying the model.",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional FunFact YAML configuration.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_scene(
        args.scene,
        load_response_cache_log_dir=args.load_response_cache_log_dir,
        dataset_root=str(args.dataset_root) if args.dataset_root else None,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
