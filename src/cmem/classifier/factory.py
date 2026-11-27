"""Deprecated import path: this module moved to `cmem.criticality.factory`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.classifier.factory is deprecated, import cmem.criticality.factory instead", DeprecationWarning, stacklevel=2)

import cmem.criticality.factory as _new  # noqa: E402

sys.modules[__name__] = _new
