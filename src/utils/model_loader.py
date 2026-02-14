"""Model loading utilities for API and local LLM backends.

Provides a unified interface to load OpenAI-compatible API clients,
HuggingFace text-generation pipelines, and vLLM engines.
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)


def load_model(
    config: Dict[str, Any],
) -> Tuple[Any, str]:
    """Load an LLM based on the pipeline configuration.

    Selects the appropriate backend (API, HuggingFace pipeline, or vLLM)
    based on the ``llm_backend`` field in the config.

    Args:
        config: Pipeline configuration dictionary. Expected keys:
            - llm_backend: "api" or "local"
            - api_model / api_endpoint / api_key_env (for API)
            - hf_model / enable_vllm (for local)
            - model_params (optional overrides)
            - sampling_params (generation parameters)

    Returns:
        A tuple of ``(model_or_client, backend_type)`` where backend_type
        is one of "api", "huggingface", or "vllm".

    Raises:
        ValueError: If the backend type is not recognized.
        ImportError: If required packages are not installed.
    """
    backend = config.get("llm_backend", "api")

    if backend == "api":
        return _load_api_client(config), "api"
    elif backend == "local":
        if config.get("enable_vllm", False):
            return _load_vllm_model(config), "vllm"
        else:
            return _load_hf_pipeline(config), "huggingface"
    else:
        raise ValueError(f"Unknown llm_backend: '{backend}'. Use 'api' or 'local'.")


def _load_api_client(config: Dict[str, Any]) -> Any:
    """Load an OpenAI-compatible API client.

    Args:
        config: Pipeline configuration with API settings.

    Returns:
        An ``openai.OpenAI`` client instance.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "The 'openai' package is required for API-based generation. "
            "Install it with: pip install openai>=1.0.0"
        )

    api_key_env = config.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ValueError(
            f"API key not found. Set the '{api_key_env}' environment variable."
        )

    kwargs: Dict[str, Any] = {"api_key": api_key}
    endpoint = config.get("api_endpoint")
    if endpoint:
        kwargs["base_url"] = endpoint

    client = OpenAI(**kwargs)
    logger.info(
        "Loaded OpenAI client (model=%s, endpoint=%s)",
        config.get("api_model", "gpt-4o"),
        endpoint or "default",
    )
    return client


def _load_hf_pipeline(config: Dict[str, Any]) -> Any:
    """Load a HuggingFace text-generation pipeline.

    Args:
        config: Pipeline configuration with local model settings.

    Returns:
        A ``transformers.pipeline`` instance for text generation.
    """
    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError:
        raise ImportError(
            "The 'transformers' and 'torch' packages are required for local models. "
            "Install them with: pip install transformers torch"
        )

    model_name = config.get("hf_model", "Qwen/Qwen2.5-7B-Instruct")
    model_params = config.get("model_params", {})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = hf_pipeline(
        "text-generation",
        model=model_name,
        device=device,
        trust_remote_code=True,
        **model_params,
    )
    logger.info("Loaded HuggingFace pipeline: %s on %s", model_name, device)
    return pipe


def _load_vllm_model(config: Dict[str, Any]) -> Any:
    """Load a vLLM inference engine.

    Args:
        config: Pipeline configuration with vLLM settings.

    Returns:
        A ``vllm.LLM`` instance.
    """
    try:
        from vllm import LLM
    except ImportError:
        raise ImportError(
            "The 'vllm' package is required for vLLM acceleration. "
            "Install it with: pip install vllm"
        )

    model_name = config.get("hf_model", "Qwen/Qwen2.5-7B-Instruct")
    model_params = config.get("model_params", {})

    llm = LLM(
        model=model_name,
        trust_remote_code=True,
        **model_params,
    )
    logger.info("Loaded vLLM engine: %s", model_name)
    return llm
