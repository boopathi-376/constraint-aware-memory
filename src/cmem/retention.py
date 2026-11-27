"""Deprecated import path: this module moved to `cmem.research.retention`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.retention is deprecated, import cmem.research.retention instead", DeprecationWarning, stacklevel=2)

import cmem.research.retention as _new  # noqa: E402

sys.modules[__name__] = _new
