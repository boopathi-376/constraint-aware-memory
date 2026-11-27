"""Deprecated import path: this module moved to `cmem.research.baseline`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.baseline is deprecated, import cmem.research.baseline instead", DeprecationWarning, stacklevel=2)

import cmem.research.baseline as _new  # noqa: E402

sys.modules[__name__] = _new
