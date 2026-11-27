"""Deprecated import path: this module moved to `cmem.criticality.keyword`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.classifier.keyword is deprecated, import cmem.criticality.keyword instead", DeprecationWarning, stacklevel=2)

import cmem.criticality.keyword as _new  # noqa: E402

sys.modules[__name__] = _new
