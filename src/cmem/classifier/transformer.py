"""Deprecated import path: this module moved to `cmem.criticality.transformer`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.classifier.transformer is deprecated, import cmem.criticality.transformer instead", DeprecationWarning, stacklevel=2)

import cmem.criticality.transformer as _new  # noqa: E402

sys.modules[__name__] = _new
