"""Tests for dataset export functionality."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exporters.dataset_exporter import DatasetExporter


class TestDatasetExporter:
    def test_jsonl_export(self, tmp_path):
        path = str(tmp_path / "output.jsonl")
        exporter = DatasetExporter(path, export_format="jsonl")
        samples = [
            {"query": "Q1", "response": "A1"},
            {"query": "Q2", "response": "A2"},
        ]
        exporter.export(samples)

        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["query"] == "Q1"

    def test_json_export(self, tmp_path):
        path = str(tmp_path / "output.json")
        exporter = DatasetExporter(path, export_format="json")
        samples = [{"query": "Q1", "response": "A1"}]
        exporter.export(samples)

        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) == 1

    def test_sharded_export(self, tmp_path):
        path = str(tmp_path / "output.jsonl")
        exporter = DatasetExporter(path, export_format="jsonl", shard_size=2)
        samples = [{"text": f"sample {i}"} for i in range(5)]
        exporter.export(samples)

        shard_files = list(tmp_path.glob("output-*-of-*.jsonl"))
        assert len(shard_files) == 3  # ceil(5/2) = 3

    def test_empty_samples(self, tmp_path):
        path = str(tmp_path / "output.jsonl")
        exporter = DatasetExporter(path, export_format="jsonl")
        exporter.export([])
        assert not Path(path).exists()

    def test_invalid_format(self):
        try:
            DatasetExporter("out.csv", export_format="csv")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
