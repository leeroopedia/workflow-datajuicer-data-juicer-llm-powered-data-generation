"""Generate question-answer pairs from source text using an LLM.

This module implements the core QA generation step: given a block of text,
an LLM is prompted to produce multiple question-answer pairs that capture
the key information in the source.

Mirrors the behaviour of Data-Juicer's ``generate_qa_from_text_mapper``.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_PATTERN = r"Human:(.*?)Assistant:(.*?)(?=Human|$)"


class QAFromTextGenerator:
    """Generate question-answer pairs from source text.

    Supports three backends:
      - **API**: OpenAI-compatible chat completion endpoint.
      - **HuggingFace**: Local ``transformers`` text-generation pipeline.
      - **vLLM**: Local vLLM ``LLM.chat()`` interface.

    Args:
        model: The loaded model or client object.
        backend: One of ``"api"``, ``"huggingface"``, or ``"vllm"``.
        model_name: Name of the model (used in API calls).
        max_num: Maximum number of QA pairs to return per text.
        output_pattern: Regex pattern to parse QA pairs from model output.
        sampling_params: Generation parameters (temperature, top_p, etc.).

    Example::

        generator = QAFromTextGenerator(client, "api", model_name="gpt-4o")
        qa_pairs = generator.generate("Python is a programming language...")
        # [("What is Python?", "Python is a programming language...")]
    """

    def __init__(
        self,
        model: Any,
        backend: str,
        model_name: str = "gpt-4o",
        max_num: Optional[int] = None,
        output_pattern: str = DEFAULT_OUTPUT_PATTERN,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.backend = backend
        self.model_name = model_name
        self.max_num = max_num
        self.output_pattern = output_pattern
        self.sampling_params = sampling_params or {
            "temperature": 0.7,
            "top_p": 0.95,
            "max_new_tokens": 1024,
        }

    def generate(self, text: str) -> List[Tuple[str, str]]:
        """Generate QA pairs from a single text passage.

        Args:
            text: Source text to generate QA pairs from.

        Returns:
            List of (question, answer) tuples.
        """
        if not text or not text.strip():
            logger.debug("Skipping empty text input")
            return []

        messages = self._build_messages(text)
        raw_output = self._call_model(messages)
        pairs = self._parse_output(raw_output)

        if self.max_num is not None and len(pairs) > self.max_num:
            pairs = pairs[: self.max_num]

        logger.debug("Generated %d QA pairs from text of length %d", len(pairs), len(text))
        return pairs

    def generate_batch(
        self, texts: List[str]
    ) -> List[List[Tuple[str, str]]]:
        """Generate QA pairs for a batch of text passages.

        Args:
            texts: List of source texts.

        Returns:
            List of QA-pair lists, one per input text.
        """
        return [self.generate(t) for t in texts]

    def _build_messages(self, text: str) -> List[Dict[str, str]]:
        """Build chat messages for QA generation.

        Args:
            text: Source text.

        Returns:
            List of message dicts with role and content.
        """
        system_prompt = (
            "You are a helpful assistant that generates high-quality "
            "question-answer pairs from the given text. For each pair, "
            "format exactly as:\n"
            "Human: <question>\n"
            "Assistant: <answer>\n\n"
            "Generate multiple diverse pairs covering key information."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generate question-answer pairs from the following text:\n\n{text}"},
        ]

    def _call_model(self, messages: List[Dict[str, str]]) -> str:
        """Call the LLM backend and return raw text output.

        Args:
            messages: Chat messages to send.

        Returns:
            Raw model output string.
        """
        if self.backend == "api":
            return self._call_api(messages)
        elif self.backend == "vllm":
            return self._call_vllm(messages)
        elif self.backend == "huggingface":
            return self._call_hf(messages)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _call_api(self, messages: List[Dict[str, str]]) -> str:
        """Call OpenAI-compatible API.

        Args:
            messages: Chat messages.

        Returns:
            Generated text from the API response.
        """
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.sampling_params.get("temperature", 0.7),
            "top_p": self.sampling_params.get("top_p", 0.95),
            "max_tokens": self.sampling_params.get("max_new_tokens", 1024),
        }
        response = self.model.chat.completions.create(**params)
        return response.choices[0].message.content or ""

    def _call_vllm(self, messages: List[Dict[str, str]]) -> str:
        """Call vLLM engine.

        Args:
            messages: Chat messages.

        Returns:
            Generated text from vLLM.
        """
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=self.sampling_params.get("temperature", 0.7),
            top_p=self.sampling_params.get("top_p", 0.95),
            max_tokens=self.sampling_params.get("max_new_tokens", 1024),
        )
        outputs = self.model.chat(messages, sp)
        return outputs[0].outputs[0].text

    def _call_hf(self, messages: List[Dict[str, str]]) -> str:
        """Call HuggingFace text-generation pipeline.

        Args:
            messages: Chat messages.

        Returns:
            Generated text from the HF pipeline.
        """
        params = {k: v for k, v in self.sampling_params.items() if k != "max_new_tokens"}
        params["max_new_tokens"] = self.sampling_params.get("max_new_tokens", 1024)
        response = self.model(messages, return_full_text=False, **params)
        return response[0]["generated_text"]

    def _parse_output(self, raw_output: str) -> List[Tuple[str, str]]:
        """Parse QA pairs from raw model output using the configured pattern.

        Args:
            raw_output: Raw text output from the model.

        Returns:
            List of (question, answer) tuples.
        """
        if not raw_output:
            return []

        matches = re.findall(self.output_pattern, raw_output, re.DOTALL)
        pairs = []
        for match in matches:
            question = match[0].strip()
            answer = match[1].strip()
            if question and answer:
                pairs.append((question, answer))

        if not pairs:
            logger.warning("Could not parse QA pairs from model output")

        return pairs
