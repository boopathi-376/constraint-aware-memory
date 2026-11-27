"""Deprecated import path: this module moved to `cmem.research.annotation`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.annotation is deprecated, import cmem.research.annotation instead", DeprecationWarning, stacklevel=2)

import cmem.research.annotation as _new  # noqa: E402

sys.modules[__name__] = _new
