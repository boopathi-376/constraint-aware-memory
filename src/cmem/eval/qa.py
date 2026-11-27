"""Deprecated import path: this module moved to `cmem.research.eval.qa`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.eval.qa is deprecated, import cmem.research.eval.qa instead", DeprecationWarning, stacklevel=2)

import cmem.research.eval.qa as _new  # noqa: E402

sys.modules[__name__] = _new
