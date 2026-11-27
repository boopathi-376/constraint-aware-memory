"""Deprecated import path: this module moved to `cmem.answering.answerer`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.agents.answerer is deprecated, import cmem.answering.answerer instead", DeprecationWarning, stacklevel=2)

import cmem.answering.answerer as _new  # noqa: E402

sys.modules[__name__] = _new
