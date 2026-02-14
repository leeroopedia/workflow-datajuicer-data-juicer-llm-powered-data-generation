"""Filter samples based on text length.

Removes samples whose text (or a specified field) falls outside
a min/max character length range. Useful both as a pre-filter on
source data and as a post-filter on generated content.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class TextLengthFilter:
    """Filter samples by text length.

    Args:
        min_len: Minimum character length (inclusive). Defaults to 0.
        max_len: Maximum character length (inclusive). Defaults to no limit.
        field: Which field to check. Defaults to "text".

    Example::

        f = TextLengthFilter(min_len=100, max_len=50000)
        kept = f.filter(samples)
    """

    def __init__(
        self,
        min_len: int = 0,
        max_len: Optional[int] = None,
        field: str = "text",
    ) -> None:
        self.min_len = min_len
        self.max_len = max_len
        self.field = field

    def filter(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter a list of samples by text length.

        Args:
            samples: List of sample dicts.

        Returns:
            Filtered list containing only samples within the length bounds.
        """
        original_count = len(samples)
        result = [s for s in samples if self._keep(s)]
        removed = original_count - len(result)
        if removed > 0:
            logger.info(
                "TextLengthFilter on '%s': removed %d / %d samples (min=%s, max=%s)",
                self.field, removed, original_count, self.min_len, self.max_len,
            )
        return result

    def _keep(self, sample: Dict[str, Any]) -> bool:
        """Check whether a sample passes the length filter.

        Args:
            sample: A single sample dict.

        Returns:
            True if the sample should be kept.
        """
        text = sample.get(self.field, "")
        if not isinstance(text, str):
            text = str(text) if text is not None else ""

        length = len(text)
        if length < self.min_len:
            return False
        if self.max_len is not None and length > self.max_len:
            return False
        return True
