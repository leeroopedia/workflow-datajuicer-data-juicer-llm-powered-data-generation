"""Calibrate question-answer pairs using an LLM for improved accuracy.

Given an existing QA pair and optional reference text, the calibrator
asks an LLM to refine the question and answer for factual accuracy,
clarity, and consistency with the source material.

Mirrors the behaviour of Data-Juicer's ``calibrate_qa_mapper``.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that calibrates question-answer pairs. "
    "Given a reference passage and a question-answer pair, refine both the "
    "question and the answer so that:\n"
    "1. The question is clear and unambiguous.\n"
    "2. The answer is accurate with respect to the reference.\n"
    "3. The answer is concise yet complete.\n\n"
    "Output exactly in this format:\n"
    "【Question】\n<refined question>\n"
    "【Answer】\n<refined answer>"
)

DEFAULT_INPUT_TEMPLATE = "{reference}\n{qa_pair}"
DEFAULT_REFERENCE_TEMPLATE = "【Reference】\n{}"
DEFAULT_QA_PAIR_TEMPLATE = "【Question】\n{}\n【Answer】\n{}"
DEFAULT_OUTPUT_PATTERN = r"【Question】\s*(.*?)\s*【Answer】\s*(.*)"


class QACalibrator:
    """Calibrate QA pairs using an LLM.

    Sends existing QA pairs along with their source reference text to an
    LLM, which returns refined versions of both the question and answer.

    Args:
        model: The loaded API client.
        model_name: Model identifier for API calls.
        system_prompt: System prompt controlling calibration behaviour.
        input_template: Template for building user input.
        reference_template: Template for wrapping reference text.
        qa_pair_template: Template for wrapping the QA pair.
        output_pattern: Regex for parsing calibrated output.
        try_num: Number of retry attempts on failure.
        sampling_params: Generation parameters.

    Example::

        calibrator = QACalibrator(client, model_name="gpt-4o")
        q, a = calibrator.calibrate(
            question="What is Python?",
            answer="A language.",
            reference="Python is a high-level programming language..."
        )
    """

    def __init__(
        self,
        model: Any,
        model_name: str = "gpt-4o",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        input_template: str = DEFAULT_INPUT_TEMPLATE,
        reference_template: str = DEFAULT_REFERENCE_TEMPLATE,
        qa_pair_template: str = DEFAULT_QA_PAIR_TEMPLATE,
        output_pattern: str = DEFAULT_OUTPUT_PATTERN,
        try_num: int = 3,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.input_template = input_template
        self.reference_template = reference_template
        self.qa_pair_template = qa_pair_template
        self.output_pattern = output_pattern
        self.try_num = try_num
        self.sampling_params = sampling_params or {
            "temperature": 0.7,
            "top_p": 0.95,
            "max_new_tokens": 1024,
        }

    def calibrate(
        self,
        question: str,
        answer: str,
        reference: str = "",
    ) -> Tuple[str, str]:
        """Calibrate a single QA pair.

        Args:
            question: The original question.
            answer: The original answer.
            reference: Optional reference text for grounding.

        Returns:
            A tuple of (calibrated_question, calibrated_answer).
            Returns the original pair if calibration fails.
        """
        messages = self._build_messages(question, answer, reference)

        for attempt in range(1, self.try_num + 1):
            try:
                raw_output = self._call_api(messages)
                result = self._parse_output(raw_output)
                if result is not None:
                    logger.debug("Calibrated QA pair on attempt %d", attempt)
                    return result
                logger.warning("Parse failed on attempt %d, retrying...", attempt)
            except Exception as e:
                logger.warning("API call failed on attempt %d: %s", attempt, e)

        logger.warning("Calibration failed after %d attempts, returning original", self.try_num)
        return question, answer

    def calibrate_batch(
        self,
        samples: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """Calibrate a batch of QA samples.

        Args:
            samples: List of dicts with "query", "response", and optionally "text" keys.

        Returns:
            List of dicts with calibrated "query" and "response" fields.
        """
        results = []
        for sample in samples:
            q, a = self.calibrate(
                question=sample.get("query", ""),
                answer=sample.get("response", ""),
                reference=sample.get("text", ""),
            )
            updated = dict(sample)
            updated["query"] = q
            updated["response"] = a
            results.append(updated)
        return results

    def _build_messages(
        self, question: str, answer: str, reference: str
    ) -> List[Dict[str, str]]:
        """Build chat messages for calibration.

        Args:
            question: Original question.
            answer: Original answer.
            reference: Reference text.

        Returns:
            List of message dicts.
        """
        ref_text = self.reference_template.format(reference) if reference else ""
        qa_text = self.qa_pair_template.format(question, answer)
        user_input = self.input_template.format(reference=ref_text, qa_pair=qa_text)

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

    def _call_api(self, messages: List[Dict[str, str]]) -> str:
        """Call the OpenAI-compatible API.

        Args:
            messages: Chat messages.

        Returns:
            Raw model output string.
        """
        response = self.model.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.sampling_params.get("temperature", 0.7),
            top_p=self.sampling_params.get("top_p", 0.95),
            max_tokens=self.sampling_params.get("max_new_tokens", 1024),
        )
        return response.choices[0].message.content or ""

    def _parse_output(self, raw_output: str) -> Optional[Tuple[str, str]]:
        """Parse calibrated QA from model output.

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
