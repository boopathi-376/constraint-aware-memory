"""Deprecated import path: this module moved to `cmem.safety.conflict`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.conflict is deprecated, import cmem.safety.conflict instead", DeprecationWarning, stacklevel=2)

import cmem.safety.conflict as _new  # noqa: E402

sys.modules[__name__] = _new
