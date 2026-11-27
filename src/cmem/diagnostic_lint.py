"""Deprecated import path: this module moved to `cmem.research.diagnostic_lint`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.diagnostic_lint is deprecated, import cmem.research.diagnostic_lint instead", DeprecationWarning, stacklevel=2)

import cmem.research.diagnostic_lint as _new  # noqa: E402

sys.modules[__name__] = _new
