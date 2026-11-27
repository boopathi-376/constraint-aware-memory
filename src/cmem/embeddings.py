"""Deprecated import path: this module moved to `cmem.retrieval.embeddings`. The old name is the SAME module object (private names and
monkeypatching behave as before)."""
import sys
import warnings

warnings.warn("cmem.embeddings is deprecated, import cmem.retrieval.embeddings instead", DeprecationWarning, stacklevel=2)

import cmem.retrieval.embeddings as _new  # noqa: E402

sys.modules[__name__] = _new
