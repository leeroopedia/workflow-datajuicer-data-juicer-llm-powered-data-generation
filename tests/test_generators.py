"""Tests for the QA generator's parsing logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generators.qa_from_text import QAFromTextGenerator


class TestQAFromTextParser:
    """Test the output parsing without needing an actual LLM."""

    def _make_generator(self, **kwargs):
        """Create a generator with a dummy model (parsing-only tests)."""
        return QAFromTextGenerator(
            model=None,
            backend="api",
            **kwargs,
        )

    def test_parse_single_pair(self):
        gen = self._make_generator()
        raw = "Human: What is Python?\nAssistant: A programming language."
        pairs = gen._parse_output(raw)
        assert len(pairs) == 1
        assert pairs[0][0] == "What is Python?"
        assert pairs[0][1] == "A programming language."

    def test_parse_multiple_pairs(self):
        gen = self._make_generator()
        raw = (
            "Human: Q1?\nAssistant: A1.\n"
            "Human: Q2?\nAssistant: A2."
        )
        pairs = gen._parse_output(raw)
        assert len(pairs) == 2

    def test_parse_empty_output(self):
        gen = self._make_generator()
        assert gen._parse_output("") == []
        assert gen._parse_output(None) == []

    def test_max_num_limits_pairs(self):
        gen = self._make_generator(max_num=1)
        raw = (
            "Human: Q1?\nAssistant: A1.\n"
            "Human: Q2?\nAssistant: A2."
        )
        # Parsing returns all, but generate() limits via max_num
        pairs = gen._parse_output(raw)
        assert len(pairs) == 2  # parse_output doesn't limit

    def test_skip_empty_text(self):
        gen = self._make_generator()
        result = gen.generate("")
        assert result == []
