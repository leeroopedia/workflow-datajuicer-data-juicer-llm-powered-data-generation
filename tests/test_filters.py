"""Tests for filter operators."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.filters.text_length_filter import TextLengthFilter
from src.filters.dedup_filter import DeduplicationFilter


class TestTextLengthFilter:
    def test_min_length(self):
        f = TextLengthFilter(min_len=10)
        samples = [
            {"text": "short"},
            {"text": "this is a longer text passage"},
        ]
        result = f.filter(samples)
        assert len(result) == 1
        assert result[0]["text"] == "this is a longer text passage"

    def test_max_length(self):
        f = TextLengthFilter(max_len=10)
        samples = [
            {"text": "short"},
            {"text": "this is a longer text passage"},
        ]
        result = f.filter(samples)
        assert len(result) == 1
        assert result[0]["text"] == "short"

    def test_custom_field(self):
        f = TextLengthFilter(min_len=5, field="response")
        samples = [
            {"text": "a", "response": "this is long enough"},
            {"text": "b", "response": "no"},
        ]
        result = f.filter(samples)
        assert len(result) == 1
        assert result[0]["text"] == "a"

    def test_no_filter(self):
        f = TextLengthFilter()
        samples = [{"text": "hello"}, {"text": "world"}]
        result = f.filter(samples)
        assert len(result) == 2

    def test_empty_input(self):
        f = TextLengthFilter(min_len=1)
        result = f.filter([])
        assert result == []


class TestDeduplicationFilter:
    def test_removes_exact_duplicates(self):
        dedup = DeduplicationFilter(fields=["query", "response"])
        samples = [
            {"query": "What is Python?", "response": "A language."},
            {"query": "What is Python?", "response": "A language."},
            {"query": "What is Java?", "response": "A language."},
        ]
        result = dedup.filter(samples)
        assert len(result) == 2

    def test_preserves_order(self):
        dedup = DeduplicationFilter(fields=["text"])
        samples = [
            {"text": "first"},
            {"text": "second"},
            {"text": "first"},
        ]
        result = dedup.filter(samples)
        assert len(result) == 2
        assert result[0]["text"] == "first"
        assert result[1]["text"] == "second"

    def test_no_duplicates(self):
        dedup = DeduplicationFilter(fields=["text"])
        samples = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        result = dedup.filter(samples)
        assert len(result) == 3
