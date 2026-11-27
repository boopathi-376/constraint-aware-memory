"""Deprecated import path: this module moved to `cmem.management.policies`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.policies is deprecated, import cmem.management.policies instead", DeprecationWarning, stacklevel=2)

import cmem.management.policies as _new  # noqa: E402

sys.modules[__name__] = _new
