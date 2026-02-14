#!/usr/bin/env python3
"""Run the LLM-Powered Data Generation Pipeline.

Loads a YAML configuration, executes the pipeline of pre-filters,
LLM-based generators, post-filters, and exports the result.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config config/examples/api_generation.yaml
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.pipelines.generation_pipeline import GenerationPipeline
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
        help="Override the input dataset path from the config.",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default=None,
        help="Override the export path from the config.",
    )
    parser.add_argument(
        "--llm-backend",
        type=str,
        choices=["api", "local"],
        default=None,
        help="Override the LLM backend (api or local).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Build overrides from CLI flags
    overrides = {}
    if args.dataset_path:
        overrides["dataset_path"] = args.dataset_path
    if args.export_path:
        overrides["export_path"] = args.export_path
    if args.llm_backend:
        overrides["llm_backend"] = args.llm_backend

    logger.info("Loading config from %s", args.config)
    config = load_config(args.config, overrides=overrides)

    pipeline = GenerationPipeline(config)
    samples = pipeline.run()

    logger.info("Done. Generated %d samples.", len(samples))


if __name__ == "__main__":
    main()
