#!/usr/bin/env python3
"""Run LLM inference at scale using the Ray vLLM pipeline.

Uses Ray Data and vLLM to run batch LLM inference across a Ray cluster.
Suitable for large-scale data generation workloads.

Prerequisites:
    - A running Ray cluster (e.g. ``ray start --head --num-gpus=1``)
    - GPU-capable nodes with vLLM installed

Usage:
    python scripts/run_ray_pipeline.py --config config/examples/ray_vllm_pipeline.yaml
    python scripts/run_ray_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML pipeline configuration file.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Override the input dataset path.",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default=None,
        help="Override the export path.",
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Run in vision-language model (VLM) mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Loading config from %s", args.config)

    # Minimal config validation for Ray pipeline
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config file not found: %s", args.config)
        sys.exit(1)

    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset_path = args.dataset_path or config.get("dataset_path")
    export_path = args.export_path or config.get("export_path")

    if not dataset_path:
        logger.error("No dataset_path specified in config or CLI")
        sys.exit(1)

    # Import Ray dependencies
    try:
        import ray
        from ray.data import read_json
    except ImportError:
        logger.error(
            "Ray is required for the Ray vLLM pipeline. "
            "Install with: pip install 'ray[data]'"
        )
        sys.exit(1)

    from src.pipelines.ray_vllm_pipeline import RayVLLMPipeline

    # Initialize Ray if not already connected
    if not ray.is_initialized():
        ray.init()
        logger.info("Ray initialized: %s", ray.cluster_resources())

    # Load dataset into Ray
    logger.info("Loading dataset from %s", dataset_path)
    ds = read_json(dataset_path)
    logger.info("Loaded %d rows", ds.count())

    # Create and run the pipeline
    pipeline = RayVLLMPipeline(
        model_name=config.get("hf_model", "Qwen/Qwen2.5-7B-Instruct"),
        system_prompt=config.get("system_prompt"),
        accelerator_type=config.get("accelerator_type"),
        engine_kwargs=config.get("engine_kwargs"),
        sampling_params=config.get("sampling_params"),
        query_key=config.get("query_key", config.get("text_key", "text")),
        response_key=config.get("response_key", "response"),
        is_vlm=args.vlm,
    )

    result_ds = pipeline.run(ds)

    # Export results
    if export_path:
        Path(export_path).parent.mkdir(parents=True, exist_ok=True)
        export_format = config.get("export_format", "jsonl")
        logger.info("Exporting to %s (format=%s)", export_path, export_format)

        if export_format == "parquet":
            result_ds.write_parquet(export_path)
        else:
            result_ds.write_json(export_path)

        logger.info("Export complete")

    logger.info("Ray vLLM pipeline finished")


if __name__ == "__main__":
    main()
