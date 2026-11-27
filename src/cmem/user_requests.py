"""Deprecated import path: this module moved to `cmem.safety.user_requests`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.user_requests is deprecated, import cmem.safety.user_requests instead", DeprecationWarning, stacklevel=2)

import cmem.safety.user_requests as _new  # noqa: E402

sys.modules[__name__] = _new
