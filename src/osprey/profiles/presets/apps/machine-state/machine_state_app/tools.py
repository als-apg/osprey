"""The application's tool server: runs beside the agent, reaches the backend by the panel door.

The tools give the agent what the view in the Channels tab gives a person. Four read:
``machine_state_status``, ``machine_state_list``, ``machine_state_open`` and
``machine_state_compare``. ``machine_state_save`` and ``machine_state_mark``
are confirm tools: the person at the terminal is asked on every call. No tool deletes
a state, and nothing is written to the machine.
"""

from __future__ import annotations

import html
import unicodedata
from typing import TYPE_CHECKING, Annotated, Any, TypeAlias

import httpx
from fastmcp.exceptions import ToolError
from pydantic import AfterValidator, Field, TypeAdapter

from machine_state_app import (
    APP_NAME,
    COMPARE_ROUTE,
    REFERENCE_ROUTE,
    STATE_ROUTE,
    STATES_ROUTE,
    STATUS_ROUTE,
)
from machine_state_app.link import comparison_link
from machine_state_app.shapes import Cell, Comparison, Group, StateName
from osprey.apps.sdk import (
    ApprovalRefused,
    agent_panel_headers,
    check_approved_call,
    make_error,
    serve_tools,
    web_terminal_url,
)

if TYPE_CHECKING:
    from fastmcp import FastMCP

#: A call's bound, in seconds. It is longer than the panel's own ``read_timeout_s``, so
#: the backend's sentence arrives before the tool gives up.
TIMEOUT_S = 75.0
#: The rows an answer shows unless asked for more.
DEFAULT_MAX_ROWS = 100
#: How much of one argument the approval shows. A longer one is cut there, and a person
#: confirms what they can read.
MAX_SHOWN_CHARS = 500
#: The transport panel calls go over; ``None`` is the network. Tests route it to the backend.
TRANSPORT: httpx.AsyncBaseTransport | None = None

MaxRows: TypeAlias = Annotated[int, Field(ge=1)]


def shown_chars(text: str) -> int:
    """The most characters the approval takes to show *text*.

    It spells out a quote, a ``&`` and a ``<``, and every character that would not show.
    """
    return sum(
        len(html.escape(char) if char.isprintable() and char != "\\" else f"\\x{{{ord(char):x}}}")
        for char in text
    )


def _shown_whole(text: str) -> str:
    """*text*, if the approval shows all of it."""
    if (length := shown_chars(text)) > MAX_SHOWN_CHARS:
        raise ValueError(
            f"too long to be shown whole when the person is asked: it takes {length} of "
            f"{MAX_SHOWN_CHARS} characters, a quote, a & or a line break several of them. "
            "Shorten it with the person."
        )
    return text


def _stored_as_given(name: str) -> str:
    """*name*, if a state of that name is stored under exactly this text."""
    if any(unicodedata.category(char) == "Cc" for char in name):
        raise ValueError("a name is one line, without line breaks or control characters")
    if TypeAdapter(StateName).validate_python(name) != name:
        raise ValueError("a name starts and ends without a space")
    return name


#: An argument the person confirms: the approval shows all of it.
Shown: TypeAlias = Annotated[str, AfterValidator(_shown_whole)]
ShownName: TypeAlias = Annotated[Shown, AfterValidator(_stored_as_given)]

#: What the server tells the assistant before any tool description.
INSTRUCTIONS = (
    "Machine states: the values of the facility's chosen channels on the real machine, saved "
    "and compared. A side of a comparison is the machine now, a saved state or a past time "
    "from the archiver. Saving a state and marking the reference ask the person on every "
    "call; do either only when asked to. Nothing is ever written to the machine."
)


async def _call(
    method: str,
    route: str,
    *,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> Any:
    """Ask one backend route through the panel door for its JSON, ``None`` when it has none."""
    url = f"{web_terminal_url()}/panel/{APP_NAME}{route}"
    # A request that changes something may have been carried out without an answer.
    unknown = (
        "" if method == "GET" else " It may have been done: read machine_state_list before a retry."
    )
    try:
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S, transport=TRANSPORT, trust_env=False
        ) as client:
            response = await client.request(
                method, url, params=params, json=body, headers=agent_panel_headers()
            )
    except httpx.HTTPError as exc:
        make_error("unreachable", f"{route} did not answer: {type(exc).__name__}.{unknown}")
    # 503 is the backend's own answer, with a sentence: it cannot read its saved states.
    if response.is_client_error or response.status_code == 503:
        raise ApprovalRefused("backend_refused", _detail(response))
    if not response.is_success:
        make_error(
            "unreachable",
            f"{route} answered {response.status_code}: {_detail(response).rstrip('.')}.{unknown}",
        )
    return response.json() if response.content else None


def _detail(response: httpx.Response) -> str:
    """The sentence of a refusal: the backend's ``detail``, or the terminal's plain text."""
    text = response.text or response.reason_phrase
    try:
        body = response.json()
    except ValueError:
        return text
    return str(body["detail"]) if isinstance(body, dict) and "detail" in body else text


def _link(a: str, b: str, **narrowed: Any) -> dict[str, str]:
    """The link that opens the comparison of *a* with *b* in the Channels tab."""
    return {"panel": comparison_link(a, b, **narrowed)}


async def machine_state_status() -> dict[str, Any]:
    """Say whether machine states can be used on this login, and what there is to compare.

    Read it first when a machine state tool refuses, and to learn the systems of the
    facility's list. ``available`` false comes with the ``reason``: pass it on. ``archive``
    says whether past times can be read. ``reference`` is the saved state everybody
    compares with, or null when none is marked.
    """
    answer: dict[str, Any] = await _call("GET", STATUS_ROUTE)
    reference = answer["reference"]
    if reference is not None and reference["unusable"] is None:
        answer["links"] = _link("reference", "now")
    return answer


async def machine_state_list(max_rows: MaxRows = DEFAULT_MAX_ROWS) -> dict[str, Any]:
    """List the saved machine states, newest first, without their values.

    ``at`` is the time a state's values are of, ``saved_at`` when it was saved, and
    ``by_agent`` that the person had the agent save it. ``missing_count`` counts its channels
    without a value, and ``unusable`` says why a state cannot be read. The list was cut when
    ``states_shown`` is below ``states_total``.

    Args:
        max_rows: The most states shown.
    """
    states: list[dict[str, Any]] = await _call("GET", STATES_ROUTE)
    for state in states:
        if state["unusable"] is None:
            state["links"] = _link(f"state:{state['id']}", "now")
    shown = states[:max_rows]
    return {"states": shown, "states_total": len(states), "states_shown": len(shown)}


async def machine_state_open(
    state_id: str,
    systems: list[str] | None = None,
    channels: list[str] | None = None,
    only_missing: bool = False,
    max_rows: MaxRows = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Read the values of one saved machine state.

    To see what differs from another moment use ``machine_state_compare``. ``channels``
    holds, by address, the list entry as it was then, the unit and the cell: the value with
    its own time, or ``missing``, the reason there is none. ``channel_count`` counts the whole
    state. The channels asked for were cut when ``rows_shown`` is below ``rows_total``.

    Args:
        state_id: The state's ``id``, from ``machine_state_list``.
        systems: Show the channels of these systems.
        channels: Show these channels, by exact address. Without ``systems`` and
            ``channels`` the whole state is shown.
        only_missing: Of these, show only the channels without a value, those that
            ``missing_count`` counts.
        max_rows: The most channels shown.
    """
    state: dict[str, Any] = await _call("GET", STATE_ROUTE, params={"id": state_id})
    held: dict[str, dict[str, Any]] = state["channels"]
    chosen = held
    if systems or channels:
        names, addresses = set(systems or ()), set(channels or ())
        unknown = names - {saved["entry"]["system"] for saved in held.values()}
        unknown |= addresses - held.keys()
        if unknown:
            raise ApprovalRefused(
                "not_in_state", f"The state holds no {', '.join(sorted(unknown))}."
            )
        chosen = {
            address: saved
            for address, saved in held.items()
            if address in addresses or saved["entry"]["system"] in names
        }
    if only_missing:
        chosen = {
            address: saved
            for address, saved in chosen.items()
            if Cell.model_validate(saved["cell"]).absent
        }
    shown = dict(list(chosen.items())[:max_rows])
    return {
        **state,
        "channels": shown,
        "channel_count": len(held),
        "rows_total": len(chosen),
        "rows_shown": len(shown),
        "links": _link(f"state:{state['id']}", "now"),
    }


async def machine_state_compare(
    a: str,
    b: str,
    systems: list[str] | None = None,
    groups: list[Group] | None = None,
    max_rows: MaxRows = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Compare two moments of the real machine over the facility's list of channels.

    ``counts`` has the size of every group of rows. ``rows`` holds the group ``different``,
    the settings and switches that differ, unless ``groups`` names others; ``change`` is
    ``b`` minus ``a``. Rows were cut when ``rows_shown`` is below ``rows_total``.

    No difference is no proof that the machine is unchanged: the list does not hold every
    setting, and a channel without a value was not compared. Say how many were compared and
    how many were not, and give the person the link.

    Args:
        a: One side: ``now``, ``reference`` (the marked state), ``state:<id>`` or
            ``at:<time>``, an ISO time with its zone such as
            ``at:2026-12-20T08:00:00-08:00``, read from the archiver.
        b: The other side, spelled the same way.
        systems: Compare only these systems.
        groups: The groups of rows to show in place of ``different``:
            ``readings_different`` (readings change with beam, so they are kept apart),
            ``same``, ``not_comparable``, and the rows without a value by reason:
            ``no_answer``, ``not_archived``, ``no_value_then``, ``archive_unclear`` and
            ``not_in_list``.
        max_rows: The most rows shown, all groups together.
    """
    answer = await _call("GET", COMPARE_ROUTE, params={"a": a, "b": b, "system": systems or []})
    comparison = Comparison.model_validate(answer)
    chosen: tuple[Group, ...] = tuple(dict.fromkeys(groups or ("different",)))
    rows: dict[str, list[dict[str, Any]]] = {}
    left = max_rows
    for group in chosen:
        found = [row.model_dump(mode="json") for row in comparison.rows if row.group == group]
        rows[group] = found[:left]
        left -= len(rows[group])
    counts = answer["counts"]
    return {
        **answer,
        "rows": rows,
        "rows_total": sum(counts[group] for group in chosen),
        "rows_shown": max_rows - left,
        "links": _link(a, b, systems=systems or (), show=chosen[0]),
    }


async def machine_state_save(
    name: ShownName,
    comment: Shown,
    at: Shown,
    approved_request: str = "",
) -> dict[str, Any]:
    """Save the values of the facility's list as a machine state, when the person asks for it.

    The backend reads the values itself, for the whole list. A saved state cannot be changed
    afterwards. The person is asked before every call. Tell them ``channel_count`` and
    ``missing_count``, the channels without a value. ``channel_count`` is null when the state
    was saved but could not be read again.

    Args:
        name: One line of at most 120 characters that says which state it is, as the person
            words it. No two states share a name.
        comment: What was going on, or "" when the person gave none. At most 500 characters,
            where a quote or a line break counts as several.
        at: ``now``, or a past ISO time with its zone such as ``2026-12-20T08:00:00-08:00``,
            read from the archiver.
        approved_request: Filled in by the approval; leave it empty.
    """
    check_approved_call(
        "machine_state_save",
        {"name": name, "comment": comment, "at": at, "approved_request": approved_request},
    )
    body = {"name": name, "comment": comment, "at": None if at == "now" else at}
    saved: dict[str, Any] = await _call("POST", STATES_ROUTE, body=body)
    count: int | None
    try:
        count = await _channel_count(saved["id"])
    except (ApprovalRefused, ToolError):
        # It is saved all the same, and an error here would read as if it were not.
        count = None
    return {
        **saved,
        "channel_count": count,
        "links": _link(f"state:{saved['id']}", "now"),
    }


async def machine_state_mark(name: ShownName, approved_request: str = "") -> dict[str, Any]:
    """Mark a saved machine state as the reference everybody compares with, when asked to.

    It replaces the reference marked now. The person is asked before every call. The answer
    is the state with its ``channel_count`` and ``missing_count``, the channels without a
    value.

    Args:
        name: The state's exact ``name``, from ``machine_state_list``.
        approved_request: Filled in by the approval; leave it empty.
    """
    check_approved_call("machine_state_mark", {"name": name, "approved_request": approved_request})
    states: list[dict[str, Any]] = await _call("GET", STATES_ROUTE)
    state = next((state for state in states if state["name"] == name), None)
    if state is None:
        raise ApprovalRefused(
            "unknown_state",
            f"No saved state is named {name!r}, so the reference is as it was; "
            "machine_state_list names them.",
        )
    count = await _channel_count(state["id"])
    await _call("POST", REFERENCE_ROUTE, body={"id": state["id"]})
    return {
        **state,
        "reference": True,
        "channel_count": count,
        "links": _link("reference", "now"),
    }


async def _channel_count(state_id: str) -> int:
    """How many channels a saved state holds, those without a value among them."""
    state = await _call("GET", STATE_ROUTE, params={"id": state_id})
    return len(state["channels"])


TOOLS = (
    machine_state_status,
    machine_state_list,
    machine_state_open,
    machine_state_compare,
    machine_state_save,
    machine_state_mark,
)


def register(server: FastMCP) -> None:
    """Register the application's tools on the server the SDK built for it."""
    server.instructions = INSTRUCTIONS
    for tool in TOOLS:
        server.tool()(tool)


if __name__ == "__main__":
    serve_tools(register)
