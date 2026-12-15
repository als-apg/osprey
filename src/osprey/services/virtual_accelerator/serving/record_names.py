"""The value field name of a served record: ``<record>.VAL`` is the record.

In Channel Access a record is reached under its own name and under the name
of its value field, and both are one channel. A view states the record once.
This module holds the rule the Channel Access server's name table answers by;
it imports no server library at import, so it is importable, and its rule
testable, wherever the suite runs.
"""

from __future__ import annotations

from typing import Any

__all__ = ["VALUE_FIELD", "RecordNames", "serve_value_field_names"]

#: The field name under which a record's value is also reached: in Channel
#: Access ``<record>.VAL`` is the record itself, not a second channel.
VALUE_FIELD = ".VAL"


class RecordNames(dict[str, Any]):
    """The CA server's name table, which answers ``<record>.VAL`` with the record.

    The server library answers a search and an attach from this table alone,
    by ``in`` and ``get``. Both take a name that ends in the value field and
    is no entry of its own as the name before the field, so every served
    record is reached under both names and the table holds one entry each.
    The answer is the record's own object: a read, a put, a monitor and the
    alarm state under either name are the record's, and a record dropped for
    a stopped IOC answers under neither. Every other access is the plain
    table's, so adding, dropping and rebuilding a record name it exactly.
    """

    def _record(self, name: Any) -> Any:
        if isinstance(name, str) and name.endswith(VALUE_FIELD) and not super().__contains__(name):
            return name[: -len(VALUE_FIELD)]
        return name

    def __contains__(self, name: object) -> bool:
        return super().__contains__(self._record(name))

    def get(self, name: Any, default: Any = None) -> Any:
        return super().get(self._record(name), default)


def serve_value_field_names() -> None:
    """Make the CA server's name table answer the value field name of every record.

    Done before the server is created, so the table the records are added to
    is already the answering one. Without the server library there is no
    Channel Access server and nothing to do.
    """
    try:
        from pcaspy.driver import manager  # type: ignore[import-not-found]
    except ImportError:
        return
    if not isinstance(manager.pvf, RecordNames):
        manager.pvf = RecordNames(manager.pvf)
