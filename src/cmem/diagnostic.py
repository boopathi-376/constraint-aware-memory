"""Deprecated import path: this module moved to `cmem.research.diagnostic`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.diagnostic is deprecated, import cmem.research.diagnostic instead", DeprecationWarning, stacklevel=2)

import cmem.research.diagnostic as _new  # noqa: E402

sys.modules[__name__] = _new
