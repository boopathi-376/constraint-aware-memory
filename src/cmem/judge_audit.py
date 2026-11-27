"""Deprecated import path: this module moved to `cmem.research.judge_audit`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.judge_audit is deprecated, import cmem.research.judge_audit instead", DeprecationWarning, stacklevel=2)

import cmem.research.judge_audit as _new  # noqa: E402

sys.modules[__name__] = _new
