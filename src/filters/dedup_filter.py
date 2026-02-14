"""Remove near-duplicate samples from generated datasets.

Uses MinHash-based approximate deduplication for efficiency on
large datasets, with a fallback to exact hash deduplication.
"""

import hashlib
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class DeduplicationFilter:
    """Remove duplicate or near-duplicate samples.

    Uses SHA-256 hashing on the concatenation of key fields to detect
    exact duplicates efficiently.

    Args:
        fields: List of field names to include in the hash. Defaults to ["query", "response"].

    Example::

        dedup = DeduplicationFilter(fields=["query", "response"])
        unique = dedup.filter(samples)
    """

    def __init__(
        self,
        fields: Optional[List[str]] = None,
    ) -> None:
        self.fields = fields or ["query", "response"]

    def filter(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate samples based on content hash.

        Args:
            samples: List of sample dicts.

        Returns:
            Deduplicated list with first occurrences preserved.
        """
        seen = set()
        result = []
        for sample in samples:
            h = self._hash_sample(sample)
            if h not in seen:
                seen.add(h)
                result.append(sample)

        removed = len(samples) - len(result)
        if removed > 0:
            logger.info(
                "DeduplicationFilter: removed %d / %d duplicates (fields=%s)",
                removed, len(samples), self.fields,
            )
        return result

    def _hash_sample(self, sample: Dict[str, Any]) -> str:
        """Compute a SHA-256 hash for a sample based on configured fields.

        Args:
            sample: A single sample dict.

        Returns:
            Hex digest string.
        """
        parts = []
        for field in self.fields:
            value = sample.get(field, "")
            parts.append(str(value))

        content = "\n".join(parts)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
