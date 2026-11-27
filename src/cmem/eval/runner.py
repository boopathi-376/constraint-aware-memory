"""Deprecated import path: this module moved to `cmem.research.eval.runner`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.eval.runner is deprecated, import cmem.research.eval.runner instead", DeprecationWarning, stacklevel=2)

import cmem.research.eval.runner as _new  # noqa: E402

sys.modules[__name__] = _new
