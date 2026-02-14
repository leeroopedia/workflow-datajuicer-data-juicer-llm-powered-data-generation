"""Configuration loading and validation.

Loads YAML pipeline configuration files and validates required fields.
Supports merging defaults with user-provided overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

# Required top-level keys
REQUIRED_KEYS = ["dataset_path", "export_path", "pipeline"]

# Default values for optional settings
DEFAULTS: Dict[str, Any] = {
    "text_key": "text",
    "query_key": "query",
    "response_key": "response",
    "llm_backend": "api",
    "api_model": "gpt-4o",
    "api_endpoint": None,
    "api_key_env": "OPENAI_API_KEY",
    "hf_model": "Qwen/Qwen2.5-7B-Instruct",
    "enable_vllm": False,
    "sampling_params": {
        "temperature": 0.7,
        "top_p": 0.95,
        "max_new_tokens": 1024,
    },
    "export_format": "jsonl",
    "export_shard_size": 0,
    "num_proc": 1,
    "batch_size": 8,
}


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load and validate a YAML pipeline configuration file.

    Args:
        config_path: Path to the YAML configuration file.
        overrides: Optional dict of key-value pairs to override config values.

    Returns:
        Validated configuration dictionary with defaults applied.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required keys are missing from the configuration.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    # Apply defaults for missing optional keys
    for key, default_value in DEFAULTS.items():
        if key not in config:
            config[key] = default_value

    # Apply CLI overrides
    if overrides:
        config.update(overrides)

    # Validate required keys
    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Validate pipeline structure
    _validate_pipeline(config["pipeline"])

    logger.info("Loaded config from %s (%d pipeline steps)", config_path, len(config["pipeline"]))
    return config


def _validate_pipeline(pipeline: List[Dict[str, Any]]) -> None:
    """Validate the pipeline step definitions.

    Args:
        pipeline: List of operator step definitions.

    Raises:
        ValueError: If any step is missing the 'operator' key.
    """
    if not isinstance(pipeline, list) or len(pipeline) == 0:
        raise ValueError("'pipeline' must be a non-empty list of operator steps")

    valid_operators = {
        "text_length_filter",
        "language_filter",
        "generate_qa_from_text",
        "calibrate_qa",
        "optimize_qa",
        "deduplicate",
    }

    for i, step in enumerate(pipeline):
        if "operator" not in step:
            raise ValueError(f"Pipeline step {i} missing 'operator' key")
        op_name = step["operator"]
        if op_name not in valid_operators:
            logger.warning(
                "Unknown operator '%s' at step %d. Valid operators: %s",
                op_name, i, valid_operators,
            )
