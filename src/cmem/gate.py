"""Deprecated import path: this module moved to `cmem.safety.gate`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.gate is deprecated, import cmem.safety.gate instead", DeprecationWarning, stacklevel=2)

import cmem.safety.gate as _new  # noqa: E402

sys.modules[__name__] = _new
