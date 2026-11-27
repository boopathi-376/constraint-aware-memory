"""Deprecated import path: this module moved to `cmem.research.consensus`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.consensus is deprecated, import cmem.research.consensus instead", DeprecationWarning, stacklevel=2)

import cmem.research.consensus as _new  # noqa: E402

sys.modules[__name__] = _new
