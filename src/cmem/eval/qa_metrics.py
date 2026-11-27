"""Deprecated import path: this module moved to `cmem.research.eval.qa_metrics`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.eval.qa_metrics is deprecated, import cmem.research.eval.qa_metrics instead", DeprecationWarning, stacklevel=2)

import cmem.research.eval.qa_metrics as _new  # noqa: E402

sys.modules[__name__] = _new
