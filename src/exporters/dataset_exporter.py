"""Export generated datasets to JSONL, JSON, or Parquet format.

Handles writing the final processed dataset to disk, with optional
sharding for large datasets.

Mirrors the export behaviour of Data-Juicer's ``Exporter`` class.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class DatasetExporter:
    """Export a list of samples to a file on disk.

    Supports JSONL (one JSON object per line), JSON (array), and
    Parquet formats. Large datasets can be sharded.

    Args:
        export_path: Output file path.
        export_format: File format — ``"jsonl"``, ``"json"``, or ``"parquet"``.
        shard_size: Maximum number of samples per shard. 0 means no sharding.

    Example::

        exporter = DatasetExporter("output/data.jsonl")
        exporter.export(samples)
    """

    def __init__(
        self,
        export_path: str,
        export_format: str = "jsonl",
        shard_size: int = 0,
    ) -> None:
        self.export_path = export_path
        self.export_format = export_format.lower()
        self.shard_size = shard_size

        if self.export_format not in ("jsonl", "json", "parquet"):
            raise ValueError(
                f"Unsupported export format: '{self.export_format}'. "
                "Use 'jsonl', 'json', or 'parquet'."
            )

    def export(self, samples: List[Dict[str, Any]]) -> None:
        """Export samples to the configured output path.

        Args:
            samples: List of sample dicts to export.
        """
        if not samples:
            logger.warning("No samples to export")
            return

        # Ensure parent directory exists
        Path(self.export_path).parent.mkdir(parents=True, exist_ok=True)

        if self.shard_size > 0:
            self._export_sharded(samples)
        else:
            self._export_single(samples, self.export_path)

        logger.info(
            "Exported %d samples to %s (format=%s)",
            len(samples), self.export_path, self.export_format,
        )

    def _export_single(self, samples: List[Dict[str, Any]], path: str) -> None:
        """Export all samples to a single file.

        Args:
            samples: Samples to write.
            path: Output file path.
        """
        if self.export_format == "jsonl":
            self._to_jsonl(samples, path)
        elif self.export_format == "json":
            self._to_json(samples, path)
        elif self.export_format == "parquet":
            self._to_parquet(samples, path)

    def _export_sharded(self, samples: List[Dict[str, Any]]) -> None:
        """Export samples across multiple shard files.

        Args:
            samples: Samples to write.
        """
        path = Path(self.export_path)
        stem = path.stem
        suffix = path.suffix or f".{self.export_format}"
        parent = path.parent

        total_shards = (len(samples) + self.shard_size - 1) // self.shard_size
        for i in range(total_shards):
            start = i * self.shard_size
            end = min(start + self.shard_size, len(samples))
            shard = samples[start:end]
            shard_path = str(parent / f"{stem}-{i:05d}-of-{total_shards:05d}{suffix}")
            self._export_single(shard, shard_path)
            logger.debug("Wrote shard %d/%d (%d samples)", i + 1, total_shards, len(shard))

    @staticmethod
    def _to_jsonl(samples: List[Dict[str, Any]], path: str) -> None:
        """Write samples as JSONL.

        Args:
            samples: Samples to write.
            path: Output file path.
        """
        with open(path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    @staticmethod
    def _to_json(samples: List[Dict[str, Any]], path: str) -> None:
        """Write samples as a JSON array.

        Args:
            samples: Samples to write.
            path: Output file path.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _to_parquet(samples: List[Dict[str, Any]], path: str) -> None:
        """Write samples as Parquet using the ``datasets`` library.

        Args:
            samples: Samples to write.
            path: Output file path.
        """
        try:
            from datasets import Dataset

            ds = Dataset.from_list(samples)
            ds.to_parquet(path)
        except ImportError:
            raise ImportError(
                "The 'datasets' package is required for Parquet export. "
                "Install with: pip install datasets"
            )
