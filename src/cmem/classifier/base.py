"""Deprecated import path: this module moved to `cmem.criticality.base`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.classifier.base is deprecated, import cmem.criticality.base instead", DeprecationWarning, stacklevel=2)

import cmem.criticality.base as _new  # noqa: E402

sys.modules[__name__] = _new
