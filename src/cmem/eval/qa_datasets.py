"""Deprecated import path: this module moved to `cmem.research.eval.qa_datasets`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.eval.qa_datasets is deprecated, import cmem.research.eval.qa_datasets instead", DeprecationWarning, stacklevel=2)

import cmem.research.eval.qa_datasets as _new  # noqa: E402

sys.modules[__name__] = _new
