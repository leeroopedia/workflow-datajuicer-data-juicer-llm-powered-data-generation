"""Filter samples by detected language.

Uses a simple heuristic or an optional language detection library
to remove samples that do not match the target language.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class LanguageFilter:
    """Filter samples by language.

    When ``langdetect`` is available, uses it for accurate detection.
    Otherwise, falls back to a basic ASCII-ratio heuristic for
    English detection.

    Args:
        target_languages: Set of ISO 639-1 language codes to keep (e.g. {"en", "zh"}).
        field: Which field to check. Defaults to "text".
        min_confidence: Minimum confidence score for language detection. Defaults to 0.5.

    Example::

        f = LanguageFilter(target_languages={"en"})
        kept = f.filter(samples)
    """

    def __init__(
        self,
        target_languages: Optional[Set[str]] = None,
        field: str = "text",
        min_confidence: float = 0.5,
    ) -> None:
        self.target_languages = target_languages or {"en"}
        self.field = field
        self.min_confidence = min_confidence
        self._detector_available = False

        try:
            import langdetect  # noqa: F401
            self._detector_available = True
        except ImportError:
            logger.info(
                "langdetect not installed; using heuristic language filter. "
                "Install with: pip install langdetect"
            )

    def filter(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter samples by detected language.

        Args:
            samples: List of sample dicts.

        Returns:
            Filtered list containing only samples in the target languages.
        """
        original_count = len(samples)
        result = [s for s in samples if self._keep(s)]
        removed = original_count - len(result)
        if removed > 0:
            logger.info(
                "LanguageFilter: removed %d / %d samples (targets=%s)",
                removed, original_count, self.target_languages,
            )
        return result

    def _keep(self, sample: Dict[str, Any]) -> bool:
        """Check whether a sample is in a target language.

        Args:
            sample: A single sample dict.

        Returns:
            True if the sample should be kept.
        """
        text = sample.get(self.field, "")
        if not text or not isinstance(text, str):
            return False

        if self._detector_available:
            return self._detect_with_library(text)
        return self._detect_heuristic(text)

    def _detect_with_library(self, text: str) -> bool:
        """Detect language using langdetect library."""
        import langdetect

        try:
            results = langdetect.detect_langs(text[:500])
            for result in results:
                if result.lang in self.target_languages and result.prob >= self.min_confidence:
                    return True
        except langdetect.LangDetectException:
            pass
        return False

    def _detect_heuristic(self, text: str) -> bool:
        """Simple heuristic: check ASCII ratio for English detection."""
        if "en" not in self.target_languages:
            return True  # Cannot detect non-English without library

        ascii_chars = sum(1 for c in text if ord(c) < 128)
        ratio = ascii_chars / max(len(text), 1)
        return ratio > 0.7
