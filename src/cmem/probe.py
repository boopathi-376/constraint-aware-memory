"""Deprecated import path: this module moved to `cmem.research.probe`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.probe is deprecated, import cmem.research.probe instead", DeprecationWarning, stacklevel=2)

import cmem.research.probe as _new  # noqa: E402

sys.modules[__name__] = _new
