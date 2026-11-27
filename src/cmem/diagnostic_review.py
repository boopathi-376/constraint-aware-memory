"""Deprecated import path: this module moved to `cmem.research.diagnostic_review`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.diagnostic_review is deprecated, import cmem.research.diagnostic_review instead", DeprecationWarning, stacklevel=2)

import cmem.research.diagnostic_review as _new  # noqa: E402

sys.modules[__name__] = _new
