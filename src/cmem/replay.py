"""Deprecated import path: this module moved to `cmem.research.replay`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.replay is deprecated, import cmem.research.replay instead", DeprecationWarning, stacklevel=2)

import cmem.research.replay as _new  # noqa: E402

sys.modules[__name__] = _new
