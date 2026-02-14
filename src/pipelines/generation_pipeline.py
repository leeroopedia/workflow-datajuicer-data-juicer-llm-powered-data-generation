"""Orchestrate the full LLM-powered data generation pipeline.

Coordinates loading data, running pre-filters, generating content via
LLM operators, applying post-filters, and exporting results.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.calibrators.qa_calibrator import QACalibrator
from src.exporters.dataset_exporter import DatasetExporter
from src.filters.dedup_filter import DeduplicationFilter
from src.filters.language_filter import LanguageFilter
from src.filters.text_length_filter import TextLengthFilter
from src.generators.qa_from_text import QAFromTextGenerator
from src.optimizers.qa_optimizer import QAOptimizer
from src.utils.model_loader import load_model

logger = logging.getLogger(__name__)


class GenerationPipeline:
    """Orchestrate the LLM-powered data generation workflow.

    Executes a sequence of operators defined in the pipeline config:
    pre-filters, LLM-based generators/calibrators/optimizers, and
    post-filters. Then exports the result.

    Args:
        config: Validated pipeline configuration dictionary.

    Example::

        config = load_config("config/default.yaml")
        pipeline = GenerationPipeline(config)
        pipeline.run()
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.text_key = config.get("text_key", "text")
        self.query_key = config.get("query_key", "query")
        self.response_key = config.get("response_key", "response")

        # Lazy model loading — only loaded when an LLM operator is encountered
        self._model = None
        self._backend = None

    def run(self) -> List[Dict[str, Any]]:
        """Execute the full pipeline.

        Returns:
            The list of processed samples after all pipeline steps.
        """
        logger.info("Starting LLM-Powered Data Generation Pipeline")

        # Step 1: Load source data
        samples = self._load_data()
        logger.info("Loaded %d samples from %s", len(samples), self.config["dataset_path"])

        # Step 2-5: Execute pipeline operators in order
        for i, step in enumerate(self.config["pipeline"]):
            operator = step["operator"]
            params = step.get("params", {})
            logger.info("Step %d: %s (params=%s)", i + 1, operator, params)

            samples = self._run_operator(operator, params, samples)
            logger.info("After step %d: %d samples", i + 1, len(samples))

            if not samples:
                logger.warning("No samples remaining after step %d (%s)", i + 1, operator)
                break

        # Step 6: Export
        self._export(samples)

        logger.info("Pipeline complete. %d samples exported.", len(samples))
        return samples

    def _load_data(self) -> List[Dict[str, Any]]:
        """Load the source dataset from disk.

        Supports JSONL and JSON formats.

        Returns:
            List of sample dicts.
        """
        path = Path(self.config["dataset_path"])
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        samples = []
        suffix = path.suffix.lower()

        if suffix in (".jsonl",):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        samples.append(json.loads(line))
        elif suffix in (".json",):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data
                else:
                    samples = [data]
        elif suffix in (".parquet",):
            try:
                from datasets import Dataset

                ds = Dataset.from_parquet(str(path))
                samples = [dict(row) for row in ds]
            except ImportError:
                raise ImportError(
                    "The 'datasets' package is required for Parquet input. "
                    "Install with: pip install datasets"
                )
        else:
            raise ValueError(f"Unsupported input format: {suffix}")

        return samples

    def _run_operator(
        self, operator: str, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Dispatch a single pipeline operator.

        Args:
            operator: Operator name.
            params: Operator-specific parameters.
            samples: Current list of samples.

        Returns:
            Processed list of samples.
        """
        if operator == "text_length_filter":
            return self._run_text_length_filter(params, samples)
        elif operator == "language_filter":
            return self._run_language_filter(params, samples)
        elif operator == "deduplicate":
            return self._run_dedup(params, samples)
        elif operator == "generate_qa_from_text":
            return self._run_generate_qa(params, samples)
        elif operator == "calibrate_qa":
            return self._run_calibrate_qa(params, samples)
        elif operator == "optimize_qa":
            return self._run_optimize_qa(params, samples)
        else:
            logger.warning("Unknown operator '%s', skipping", operator)
            return samples

    def _run_text_length_filter(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply text length filter."""
        field = params.get("field", self.text_key)
        f = TextLengthFilter(
            min_len=params.get("min_len", 0),
            max_len=params.get("max_len"),
            field=field,
        )
        return f.filter(samples)

    def _run_language_filter(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply language filter."""
        targets = set(params.get("languages", ["en"]))
        field = params.get("field", self.text_key)
        f = LanguageFilter(target_languages=targets, field=field)
        return f.filter(samples)

    def _run_dedup(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply deduplication filter."""
        fields = params.get("fields", [self.query_key, self.response_key])
        f = DeduplicationFilter(fields=fields)
        return f.filter(samples)

    def _ensure_model_loaded(self) -> None:
        """Load the LLM model if not already loaded."""
        if self._model is None:
            self._model, self._backend = load_model(self.config)
            logger.info("Model loaded (backend=%s)", self._backend)

    def _run_generate_qa(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run QA generation from text.

        Each input sample produces zero or more output samples (one per
        generated QA pair), preserving original fields.
        """
        self._ensure_model_loaded()

        generator = QAFromTextGenerator(
            model=self._model,
            backend=self._backend,
            model_name=self.config.get("api_model", self.config.get("hf_model", "")),
            max_num=params.get("max_num"),
            sampling_params=self.config.get("sampling_params"),
        )

        output_samples = []
        for sample in samples:
            text = sample.get(self.text_key, "")
            qa_pairs = generator.generate(text)
            for question, answer in qa_pairs:
                new_sample = dict(sample)
                new_sample[self.query_key] = question
                new_sample[self.response_key] = answer
                output_samples.append(new_sample)

        return output_samples

    def _run_calibrate_qa(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run QA calibration."""
        self._ensure_model_loaded()

        calibrator = QACalibrator(
            model=self._model,
            model_name=self.config.get("api_model", "gpt-4o"),
            try_num=params.get("try_num", 3),
            sampling_params=self.config.get("sampling_params"),
        )

        return calibrator.calibrate_batch(
            [
                {
                    **s,
                    "query": s.get(self.query_key, ""),
                    "response": s.get(self.response_key, ""),
                    "text": s.get(self.text_key, ""),
                }
                for s in samples
            ]
        )

    def _run_optimize_qa(
        self, params: Dict[str, Any], samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run QA optimization."""
        self._ensure_model_loaded()

        optimizer = QAOptimizer(
            model=self._model,
            backend=self._backend,
            model_name=self.config.get("api_model", self.config.get("hf_model", "")),
            try_num=params.get("try_num", 3),
            sampling_params=self.config.get("sampling_params"),
        )

        return optimizer.optimize_batch(
            [
                {
                    **s,
                    "query": s.get(self.query_key, ""),
                    "response": s.get(self.response_key, ""),
                }
                for s in samples
            ]
        )

    def _export(self, samples: List[Dict[str, Any]]) -> None:
        """Export the final dataset."""
        exporter = DatasetExporter(
            export_path=self.config["export_path"],
            export_format=self.config.get("export_format", "jsonl"),
            shard_size=self.config.get("export_shard_size", 0),
        )
        exporter.export(samples)
