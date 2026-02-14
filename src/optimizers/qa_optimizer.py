"""Optimize question-answer pairs by LLM-based rewriting.

Given an existing QA pair, the optimizer asks an LLM to improve both the
question (for clarity and specificity) and the answer (for depth and
accuracy).

Mirrors the behaviour of Data-Juicer's ``optimize_qa_mapper``.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that optimizes question-answer pairs. "
    "Given a question-answer pair, rewrite both to improve:\n"
    "1. Question clarity, specificity, and natural phrasing.\n"
    "2. Answer accuracy, depth, and completeness.\n\n"
    "Output exactly in this format:\n"
    "【Question】\n<optimized question>\n"
    "【Answer】\n<optimized answer>"
)

DEFAULT_INPUT_TEMPLATE = "Here is the original question-answer pair:\n{}"
DEFAULT_QA_PAIR_TEMPLATE = "【Question】\n{}\n【Answer】\n{}"
DEFAULT_OUTPUT_PATTERN = r".*?【Question】\s*(.*?)\s*【Answer】\s*(.*)"


class QAOptimizer:
    """Optimize QA pairs using an LLM.

    Sends QA pairs to an LLM for rewriting to improve quality.
    Supports API, HuggingFace, and vLLM backends.

    Args:
        model: The loaded model or client object.
        backend: One of ``"api"``, ``"huggingface"``, or ``"vllm"``.
        model_name: Model identifier for API calls.
        system_prompt: System prompt controlling optimization.
        input_template: Template for the user prompt.
        qa_pair_template: Template for wrapping the QA pair.
        output_pattern: Regex for parsing optimized output.
        try_num: Number of retry attempts.
        sampling_params: Generation parameters.

    Example::

        optimizer = QAOptimizer(client, "api", model_name="gpt-4o")
        q, a = optimizer.optimize("What is Python?", "A language.")
    """

    def __init__(
        self,
        model: Any,
        backend: str,
        model_name: str = "gpt-4o",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        input_template: str = DEFAULT_INPUT_TEMPLATE,
        qa_pair_template: str = DEFAULT_QA_PAIR_TEMPLATE,
        output_pattern: str = DEFAULT_OUTPUT_PATTERN,
        try_num: int = 3,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.backend = backend
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.input_template = input_template
        self.qa_pair_template = qa_pair_template
        self.output_pattern = output_pattern
        self.try_num = try_num
        self.sampling_params = sampling_params or {
            "temperature": 0.7,
            "top_p": 0.95,
            "max_new_tokens": 1024,
        }

    def optimize(self, question: str, answer: str) -> Tuple[str, str]:
        """Optimize a single QA pair.

        Args:
            question: The original question.
            answer: The original answer.

        Returns:
            A tuple of (optimized_question, optimized_answer).
            Returns the original pair if optimization fails.
        """
        messages = self._build_messages(question, answer)

        for attempt in range(1, self.try_num + 1):
            try:
                raw_output = self._call_model(messages)
                result = self._parse_output(raw_output)
                if result is not None:
                    logger.debug("Optimized QA pair on attempt %d", attempt)
                    return result
                logger.warning("Parse failed on attempt %d, retrying...", attempt)
            except Exception as e:
                logger.warning("Model call failed on attempt %d: %s", attempt, e)

        logger.warning("Optimization failed after %d attempts, returning original", self.try_num)
        return question, answer

    def optimize_batch(
        self,
        samples: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """Optimize a batch of QA samples.

        Args:
            samples: List of dicts with "query" and "response" keys.

        Returns:
            List of dicts with optimized "query" and "response" fields.
        """
        results = []
        for sample in samples:
            q, a = self.optimize(
                question=sample.get("query", ""),
                answer=sample.get("response", ""),
            )
            updated = dict(sample)
            updated["query"] = q
            updated["response"] = a
            results.append(updated)
        return results

    def _build_messages(self, question: str, answer: str) -> List[Dict[str, str]]:
        """Build chat messages for optimization.

        Args:
            question: Original question.
            answer: Original answer.

        Returns:
            Message list for the LLM.
        """
        qa_text = self.qa_pair_template.format(question, answer)
        user_input = self.input_template.format(qa_text)

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

    def _call_model(self, messages: List[Dict[str, str]]) -> str:
        """Call the configured backend.

        Args:
            messages: Chat messages.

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
        """Call OpenAI-compatible API."""
        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.sampling_params.get("temperature", 0.7),
            top_p=self.sampling_params.get("top_p", 0.95),
            max_tokens=self.sampling_params.get("max_new_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    def _call_vllm(self, messages: List[Dict[str, str]]) -> str:
        """Call vLLM engine."""
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=self.sampling_params.get("temperature", 0.7),
            top_p=self.sampling_params.get("top_p", 0.95),
            max_tokens=self.sampling_params.get("max_new_tokens", 1024),
        )
        outputs = self.model.chat(messages, sp)
        return outputs[0].outputs[0].text

    def _call_hf(self, messages: List[Dict[str, str]]) -> str:
        """Call HuggingFace text-generation pipeline."""
        params = {k: v for k, v in self.sampling_params.items() if k != "max_new_tokens"}
        params["max_new_tokens"] = self.sampling_params.get("max_new_tokens", 1024)
        response = self.model(messages, return_full_text=False, **params)
        return response[0]["generated_text"]

    def _parse_output(self, raw_output: str) -> Optional[Tuple[str, str]]:
        """Parse optimized QA from model output.

        Args:
            raw_output: Raw text from the model.

        Returns:
            Tuple of (question, answer), or None if parsing fails.
        """
        match = re.search(self.output_pattern, raw_output, re.DOTALL)
        if match:
            question = match.group(1).strip()
            answer = match.group(2).strip()
            if question and answer:
                return question, answer
        return None
