"""Who may read a request.

**Visibility (D6).** A request is visible to its sender, a Notice to every
person, and every request to a receiver. :func:`visible` is the only statement
of that rule, and the record service is its only caller: it maps a caller whose
grant carries ``request_receiver`` or reads ``All`` to ``receiver=True``.

Receiver standing is the caller's now, not at filing time, so a former receiver
keeps their own requests and the Notices and nothing else. The function is pure:
it reads nothing and depends only on its arguments.
"""

from __future__ import annotations

from osprey.requests.state import KIND_NOTICE, Request

__all__ = ["visible"]


def visible(request: Request, person: str, *, receiver: bool) -> bool:
    """Return whether ``person`` may read ``request``."""
    return receiver or request.kind == KIND_NOTICE or request.sender == person
