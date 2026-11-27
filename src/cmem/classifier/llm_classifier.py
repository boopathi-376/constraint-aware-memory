"""Deprecated import path: this module moved to `cmem.criticality.llm_classifier`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.classifier.llm_classifier is deprecated, import cmem.criticality.llm_classifier instead", DeprecationWarning, stacklevel=2)

import cmem.criticality.llm_classifier as _new  # noqa: E402

sys.modules[__name__] = _new
