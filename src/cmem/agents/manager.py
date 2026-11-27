"""Deprecated import path: this module moved to `cmem.management.manager`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.agents.manager is deprecated, import cmem.management.manager instead", DeprecationWarning, stacklevel=2)

import cmem.management.manager as _new  # noqa: E402

sys.modules[__name__] = _new
