"""Where a memory came from: the audit-log reason strings that link a NEW memory to the memory it was derived from.

Two writers create a memory because of an UPDATE of an existing one, and both record the source memory id in the audit row's
reason / rationale. They build the text with the helpers below and the evaluation reads it back with `derived_from`, so the
format lives in one place (a test round-trips both writers):

  preserve_append   the gate blocked an UPDATE of memory X and ADDed its source facts instead  ("preserve_append:X")
  append_only       the append_only arm turned an UPDATE of memory X into an ADD             ("policy:append_only: UPDATE of X became an ADD")
"""
from __future__ import annotations

import re
from typing import Optional

_DERIVED = re.compile(r"(?:preserve_append:|policy:append_only: UPDATE of )(m\d+)")


def append_reason(source_id: str) -> str:
    """Reason of an ADD that replaces a blocked UPDATE of `source_id` (gate, preserve_append)."""
    return f"preserve_append:{source_id}"


def policy_update_reason(source_id: Optional[str]) -> str:
    """Reason of an ADD that replaces an UPDATE of `source_id` (append_only policy)."""
    return f"policy:append_only: UPDATE of {source_id} became an ADD"


def derived_from(text: Optional[str]) -> Optional[str]:
    """The id of the memory a new memory was derived from, read back from an audit reason / rationale (None if it was not)."""
    m = _DERIVED.search(text or "")
    return m.group(1) if m else None
