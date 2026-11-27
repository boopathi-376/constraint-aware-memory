"""Deprecated import path: this module moved to `cmem.extraction.extractor`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.agents.extractor is deprecated, import cmem.extraction.extractor instead", DeprecationWarning, stacklevel=2)

import cmem.extraction.extractor as _new  # noqa: E402

sys.modules[__name__] = _new
