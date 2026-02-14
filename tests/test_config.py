"""Tests for configuration loading and validation."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


class TestLoadConfig:
    def _write_config(self, tmp_dir: str, data: dict) -> str:
        """Write a YAML config file and return its path."""
        import yaml

        path = Path(tmp_dir) / "config.yaml"
        with open(path, "w") as f:
            yaml.dump(data, f)
        return str(path)

    def test_valid_config(self, tmp_path):
        import yaml

        config_data = {
            "dataset_path": "input.jsonl",
            "export_path": "output.jsonl",
            "pipeline": [
                {"operator": "text_length_filter", "params": {"min_len": 10}},
                {"operator": "generate_qa_from_text", "params": {"max_num": 3}},
            ],
        }
        path = self._write_config(str(tmp_path), config_data)
        config = load_config(path)

        assert config["dataset_path"] == "input.jsonl"
        assert config["export_path"] == "output.jsonl"
        assert len(config["pipeline"]) == 2
        # Defaults should be applied
        assert config["text_key"] == "text"
        assert config["llm_backend"] == "api"

    def test_missing_required_key(self, tmp_path):
        import yaml

        config_data = {
            "dataset_path": "input.jsonl",
            # Missing export_path and pipeline
        }
        path = self._write_config(str(tmp_path), config_data)

        with pytest.raises(ValueError, match="Missing required config keys"):
            load_config(path)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_overrides(self, tmp_path):
        import yaml

        config_data = {
            "dataset_path": "input.jsonl",
            "export_path": "output.jsonl",
            "pipeline": [{"operator": "generate_qa_from_text"}],
        }
        path = self._write_config(str(tmp_path), config_data)
        config = load_config(path, overrides={"export_path": "custom_output.jsonl"})

        assert config["export_path"] == "custom_output.jsonl"

    def test_empty_pipeline_raises(self, tmp_path):
        import yaml

        config_data = {
            "dataset_path": "input.jsonl",
            "export_path": "output.jsonl",
            "pipeline": [],
        }
        path = self._write_config(str(tmp_path), config_data)

        with pytest.raises(ValueError, match="non-empty list"):
            load_config(path)
