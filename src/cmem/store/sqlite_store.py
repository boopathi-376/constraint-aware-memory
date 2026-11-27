"""Deprecated import path: this module moved to `cmem.storage.sqlite_store`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.store.sqlite_store is deprecated, import cmem.storage.sqlite_store instead", DeprecationWarning, stacklevel=2)

import cmem.storage.sqlite_store as _new  # noqa: E402

sys.modules[__name__] = _new
