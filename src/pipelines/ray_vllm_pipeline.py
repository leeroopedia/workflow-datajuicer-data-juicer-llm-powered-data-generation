"""Ray vLLM pipeline for high-throughput batch LLM inference.

Manages a vLLM engine on a Ray cluster for scalable batch inference,
supporting both text-only LLM and vision-language model (VLM) workloads.

Mirrors the behaviour of Data-Juicer's ``LLMRayVLLMEnginePipeline``
and ``VLMRayVLLMEnginePipeline``.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Default vLLM engine configuration
DEFAULT_ENGINE_KWARGS: Dict[str, Any] = {
    "max_model_len": 4096,
    "tensor_parallel_size": 1,
    "pipeline_parallel_size": 1,
    "trust_remote_code": True,
    "enable_chunked_prefill": True,
    "max_num_batched_tokens": 4096,
}

DEFAULT_SAMPLING_PARAMS: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 1024,
}


class RayVLLMPipeline:
    """High-throughput batch inference using Ray and vLLM.

    This pipeline uses ``ray.data.llm.build_llm_processor`` to set up a
    vLLM engine inside Ray, enabling efficient batch processing of large
    datasets with automatic batching and GPU management.

    Args:
        model_name: HuggingFace model name or path.
        system_prompt: Optional system prompt prepended to all inputs.
        accelerator_type: GPU type hint for Ray (e.g. "A100", "V100").
        engine_kwargs: vLLM engine configuration overrides.
        sampling_params: Generation parameter overrides.
        query_key: Input field name for the text prompt.
        response_key: Output field name for generated text.
        is_vlm: Whether to run in vision-language model mode.

    Example::

        pipeline = RayVLLMPipeline(model_name="Qwen/Qwen2.5-7B-Instruct")
        output_ds = pipeline.run(ray_dataset)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        system_prompt: Optional[str] = None,
        accelerator_type: Optional[str] = None,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        sampling_params: Optional[Dict[str, Any]] = None,
        query_key: str = "query",
        response_key: str = "response",
        is_vlm: bool = False,
    ) -> None:
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.accelerator_type = accelerator_type
        self.engine_kwargs = {**DEFAULT_ENGINE_KWARGS, **(engine_kwargs or {})}
        self.sampling_params = {**DEFAULT_SAMPLING_PARAMS, **(sampling_params or {})}
        self.query_key = query_key
        self.response_key = response_key
        self.is_vlm = is_vlm

    def run(self, dataset: Any) -> Any:
        """Run batch inference on a Ray dataset.

        Args:
            dataset: A ``ray.data.Dataset`` with a column matching ``query_key``.

        Returns:
            Processed ``ray.data.Dataset`` with the ``response_key`` column
            populated with generated text.

        Raises:
            ImportError: If Ray or vLLM are not installed.
        """
        try:
            import ray
            from ray.data.llm import build_llm_processor, vLLMEngineProcessorConfig
        except ImportError:
            raise ImportError(
                "ray[data] and vllm are required for the Ray vLLM pipeline. "
                "Install with: pip install 'ray[data]' vllm"
            )

        logger.info(
            "Starting Ray vLLM pipeline (model=%s, vlm=%s, accelerator=%s)",
            self.model_name, self.is_vlm, self.accelerator_type,
        )

        # Build engine configuration
        config = vLLMEngineProcessorConfig(
            model_source=self.model_name,
            engine_kwargs=self.engine_kwargs,
            has_image=self.is_vlm,
            apply_chat_template=True,
            concurrency=1,
            batch_size=8,
        )

        # Build the LLM processor
        processor = build_llm_processor(
            config,
            preprocess=self._make_preprocess_fn(),
            postprocess=self._make_postprocess_fn(),
        )

        # Run the processor on the dataset
        result = processor(dataset)
        logger.info("Ray vLLM pipeline completed")
        return result

    def _make_preprocess_fn(self):
        """Create the preprocessing function for Ray LLM processor.

        Returns:
            A callable that transforms each row into a messages payload.
        """
        query_key = self.query_key
        system_prompt = self.system_prompt
        sampling_params = self.sampling_params

        def preprocess(row: Dict[str, Any]) -> Dict[str, Any]:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": str(row.get(query_key, ""))})
            return {"messages": messages, "sampling_params": sampling_params}

        return preprocess

    def _make_postprocess_fn(self):
        """Create the postprocessing function for Ray LLM processor.

        Returns:
            A callable that extracts the generated text from the response.
        """
        response_key = self.response_key

        def postprocess(row: Dict[str, Any]) -> Dict[str, Any]:
            generated = row.get("generated_text", "")
            row[response_key] = generated
            return row

        return postprocess
