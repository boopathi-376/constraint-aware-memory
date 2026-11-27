"""Deprecated import path: this module moved to `cmem.research.eval.datasets`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.eval.datasets is deprecated, import cmem.research.eval.datasets instead", DeprecationWarning, stacklevel=2)

import cmem.research.eval.datasets as _new  # noqa: E402

sys.modules[__name__] = _new
