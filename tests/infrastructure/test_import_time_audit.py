"""Audit: test modules must not mutate process state at import time.

Import-time mutations are the one class of cross-test pollution a fixture
cannot undo — they run during collection, in whichever worker happens to
import the module, before any fixture of any scope gets a chance to snapshot
what they overwrote. This audit walks every module under ``tests/`` and under
the connectors suite (``packages/osprey-connectors/tests``), whose harness both
suites import, and asserts that the set of import-time writes to ``os.environ``, ``sys.path``,
``sys.modules``, and sockets is *exactly* the whitelist below.

The whitelist is deliberately exact rather than a minimum: a new import-time
mutation fails this test, and removing a whitelisted one fails it too, so the
list cannot rot into a list of things that used to be true. Each whitelisted
site carries an inline ``# import-time required because ...`` comment at the
mutation itself explaining why a fixture cannot do the job.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The trees audited: the framework's suite and the connectors suite.
AUDITED_ROOTS = (REPO_ROOT / "tests", REPO_ROOT / "packages" / "osprey-connectors" / "tests")

#: ``path relative to the repository root`` -> the kinds of import-time mutation
#: allowed there.
WHITELIST: dict[str, set[str]] = {
    # libca latches EPICS_CA_* at C-library init, on the first Channel Access
    # call anywhere in the process; the ports it names are fixed at the same
    # moment for the same reason, as the harness's _ports reservations held for
    # the process.
    "tests/va/test_apply_fault.py": {"os.environ", "socket"},
    "tests/va/test_injection_live.py": {"os.environ", "socket"},
    "tests/va/test_lume_pva_seam.py": {"os.environ", "socket"},
    "tests/va/test_put_kinds_live.py": {"os.environ", "socket"},
    "tests/va/test_put_record_live.py": {"os.environ", "socket"},
    "tests/va/test_timed_passes_live.py": {"os.environ", "socket"},
    "tests/va/test_turn_by_turn_live.py": {"os.environ", "socket"},
    "tests/va/test_value_field_live.py": {"os.environ", "socket"},
    "tests/va/test_waveform_stream_live.py": {"os.environ", "socket"},
    # Deploying suites reserve their CA ports at import: the value
    # binds into module-level constants and function default arguments (which
    # evaluate at import), so a fixture would run after those bindings exist.
    "tests/e2e/_orm_stack.py": {"socket"},
    "tests/e2e/test_va_substrate_equivalence.py": {"socket"},
    # docs/source/_ext is not an installed package, and the extension under
    # test is imported at module top level.
    "tests/documentation/test_workflow_autodoc.py": {"sys.path"},
    # scripts/ is not a package: these scripts are loaded by path and
    # registered in sys.modules so their dataclasses resolve cls.__module__.
    "tests/benchmark/test_matrix.py": {"sys.modules"},
    "tests/benchmark/test_matrix_dashboard.py": {"sys.modules"},
    "tests/benchmark/test_matrix_dashboard_lanes_latency.py": {"sys.modules"},
    "tests/benchmark/test_matrix_lanes.py": {"sys.modules"},
    "tests/deployment/test_ci_workflow_wiring.py": {"sys.modules"},
    "tests/scripts/test_config_key_guard.py": {"sys.modules"},
    "tests/scripts/_check_script.py": {"sys.modules"},
    "tests/scripts/test_changelog_fragments.py": {"sys.modules"},
    "tests/scripts/test_docs_publish.py": {"sys.modules"},
    "tests/scripts/test_compat_lane.py": {"sys.modules"},
    "tests/scripts/test_compat_matrix.py": {"sys.modules"},
    "tests/scripts/test_release_streams.py": {"sys.modules"},
    "tests/models/jev/test_jev_manifest.py": {"sys.modules"},
    "tests/scripts/test_fusion_calibration.py": {"sys.modules"},
    "tests/scripts/test_bpm_polarity_picture.py": {"sys.modules"},
    # The facility overview generator is a script loaded by path; its constants
    # and rows feed module-level budgets and parametrize decorators.
    "tests/scripts/test_facility_overview.py": {"sys.modules"},
    "tests/templates/canopy/test_facility_overview_screen.py": {"sys.modules"},
    # The Teams relay ships as a service template, not a package: its
    # validation.py is loaded by path the same way, and the module-level load
    # feeds a parametrize decorator, which is evaluated at import.
    "tests/bridges/teams/test_relay_validation.py": {"sys.modules"},
    # The demo facility's element table is a script loaded by path, and its rows
    # feed a parametrize decorator the same way.
    "tests/facility/test_element_table.py": {"sys.modules"},
    "tests/facility/test_mml_parse.py": {"sys.modules"},
    "tests/scripts/test_panel_rename.py": {"sys.modules"},
    # The demo facility's booster script, loaded as the transfer-line ones
    # below are; its skip condition reads it.
    "tests/facility/test_booster_model.py": {"sys.modules", "sys.path"},
    # The demo facility's transfer-line scripts import their siblings by bare
    # name, as generate.py runs them: the loader holds the scripts folder on
    # sys.path only while one executes, and their sections feed parametrize.
    "tests/facility/test_gate_chain.py": {"sys.modules", "sys.path"},
    "tests/facility/test_transfer_decks.py": {"sys.modules", "sys.path"},
    "tests/facility/test_transfer_wiring.py": {"sys.modules", "sys.path"},
    "tests/va/e2e/conftest.py": {"socket", "sys.modules"},
    # the conftest harness scrubs FORCE_COLOR/CLICOLOR_FORCE before collection
    # imports any osprey module: osprey.cli.styles builds its Console at import
    # time, so a fixture would un-force a console that already exists.
    "packages/osprey-connectors/tests/osprey_connectors_tests/_harness/_guards.py": {"os.environ"},
    # the root conftest skips the CANOPY payload step before collection, so every
    # xdist worker holds it from its first import.
    "tests/conftest.py": {"os.environ"},
}

#: Marker every whitelisted site must carry, next to the mutation.
JUSTIFICATION_MARKER = "# import-time required because"

_MAPPING_MUTATORS = frozenset({"setdefault", "update", "pop", "clear", "popitem"})
_LIST_MUTATORS = frozenset(
    {"insert", "append", "extend", "remove", "pop", "clear", "sort", "reverse"}
)
_SOCKET_OPENERS = frozenset({"socket", "create_connection", "create_server", "socketpair"})
_PORT_HELPERS = frozenset({"bound_socket", "hold_ports", "reserved_port", "reserved_ports"})

#: Identifiers at least one of which every write the checks below detect has to
#: spell in the source: an ``os.environ`` write names ``environ`` (or
#: ``putenv``/``unsetenv``), a socket opens through ``socket`` or a port helper,
#: and ``sys.path``/``sys.modules`` need ``sys`` plus the attribute. A module
#: that spells none of them is skipped unparsed -- most of the tree, and
#: parsing it is what the audit spends its time on.
_ANY_KIND_TOKEN = re.compile(
    r"\b(?:environ|putenv|unsetenv|socket|hold_ports|bound_socket|reserved_ports?)\b"
)
_SYS_TOKEN = re.compile(r"\bsys\b")
_SYS_ATTR_TOKEN = re.compile(r"\b(?:path|modules)\b")


def _could_mutate(source: str) -> bool:
    """False only for a module that cannot contain any write the audit detects."""
    if _ANY_KIND_TOKEN.search(source):
        return True
    return bool(_SYS_TOKEN.search(source) and _SYS_ATTR_TOKEN.search(source))


def _dotted(node: ast.AST) -> str:
    """Render ``a.b.c`` attribute chains; empty string for anything else."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    return ".".join(reversed(parts))


def _target_kind(node: ast.AST) -> str | None:
    """Kind of guarded object a subscript/attribute assignment target names."""
    if isinstance(node, ast.Subscript):
        node = node.value
    dotted = _dotted(node)
    return dotted if dotted in {"os.environ", "sys.path", "sys.modules"} else None


def _node_kinds(node: ast.AST) -> set[str]:
    """Kinds of guarded state a single node writes."""
    if isinstance(node, ast.Assign | ast.Delete):
        kinds = {_target_kind(target) for target in node.targets}
    elif isinstance(node, ast.AugAssign | ast.AnnAssign):
        kinds = {_target_kind(node.target)}
    elif isinstance(node, ast.Call):
        kinds = {_call_kind(node)}
    else:
        return set()
    kinds.discard(None)
    return kinds  # type: ignore[return-value]


def _call_kind(call: ast.Call) -> str | None:
    """Kind of guarded state a call mutates, if any."""
    if isinstance(call.func, ast.Name):
        return "socket" if call.func.id in _PORT_HELPERS else None

    if not isinstance(call.func, ast.Attribute):
        return None

    receiver = _dotted(call.func.value)
    attr = call.func.attr

    if receiver in {"os.environ", "sys.modules"} and attr in _MAPPING_MUTATORS:
        return receiver
    if receiver == "sys.path" and attr in _LIST_MUTATORS:
        return "sys.path"
    if receiver == "os" and attr in {"putenv", "unsetenv"}:
        return "os.environ"
    if receiver == "socket" and attr in _SOCKET_OPENERS:
        return "socket"
    return None


def _is_main_guard(node: ast.AST) -> bool:
    """True for ``if __name__ == "__main__"`` blocks (and variants with more
    conditions), whose bodies never run under pytest's import."""
    if not isinstance(node, ast.If):
        return False
    names = {sub.id for sub in ast.walk(node.test) if isinstance(sub, ast.Name)}
    constants = {sub.value for sub in ast.walk(node.test) if isinstance(sub, ast.Constant)}
    return "__name__" in names and "__main__" in constants


def _executed_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Yield the nodes that run when ``node`` itself runs.

    Recursion stops at every function boundary: defining a function does not
    execute its body, so only decorators and default arguments are reached.
    Class bodies, control flow, and comprehensions all execute in place and
    are followed. ``__main__`` guards are skipped — pytest imports the module,
    it never runs it as a script.
    """
    for child in ast.iter_child_nodes(node):
        if _is_main_guard(child):
            continue
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            deferred = [*getattr(child, "decorator_list", []), *child.args.defaults]
            for evaluated in deferred:
                yield evaluated
                yield from _executed_nodes(evaluated)
            continue
        yield child
        yield from _executed_nodes(child)


def import_time_mutations(source: str) -> set[str]:
    """Kinds of guarded state a module writes while being imported.

    Calls to functions defined in the same module are followed, since calling
    one at import time executes its body then (this is how
    ``test_matrix_dashboard.py`` registers its ``sys.modules`` entry).
    """
    if not _could_mutate(source):
        return set()
    tree = ast.parse(source)
    local_functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }

    found: set[str] = set()
    entered: set[str] = set()
    pending: list[ast.AST] = [tree]
    while pending:
        for node in _executed_nodes(pending.pop()):
            found |= _node_kinds(node)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name in local_functions and name not in entered:
                    entered.add(name)
                    pending.append(local_functions[name])
    return found


def import_time_sites(roots: tuple[Path, ...], anchor: Path) -> dict[str, set[str]]:
    """The kinds each module under *roots* writes at import, keyed relative to *anchor*."""
    actual: dict[str, set[str]] = {}
    modules = (p for root in roots for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    for path in sorted(modules):
        mutations = import_time_mutations(path.read_text())
        if mutations:
            actual[path.relative_to(anchor).as_posix()] = mutations
    return actual


def _unlisted(actual: dict[str, set[str]]) -> dict[str, list[str]]:
    """The sites in *actual* the whitelist does not list with the same kinds."""
    return {path: sorted(kinds) for path, kinds in actual.items() if WHITELIST.get(path) != kinds}


def test_import_time_mutations_match_whitelist():
    """No test module mutates guarded state at import time off-whitelist."""
    actual = import_time_sites(AUDITED_ROOTS, REPO_ROOT)

    unlisted = _unlisted(actual)
    stale = {path: sorted(kinds) for path, kinds in WHITELIST.items() if actual.get(path) != kinds}
    assert actual == WHITELIST, (
        "Import-time mutation audit does not match the whitelist.\n"
        f"Found but not whitelisted (or different kinds): {unlisted}\n"
        f"Whitelisted but not found (or different kinds): {stale}\n"
        "Move the mutation into a fixture, or — if it genuinely cannot wait for "
        "one — add it here with an inline justification comment at the site."
    )


def test_whitelisted_sites_carry_justification():
    """Every whitelisted module explains its exemption at the mutation site."""
    missing = [
        relative_path
        for relative_path in WHITELIST
        if JUSTIFICATION_MARKER not in (REPO_ROOT / relative_path).read_text()
    ]
    assert not missing, (
        f"Whitelisted modules without a '{JUSTIFICATION_MARKER} ...' comment: {missing}\n"
        "Add the comment directly above the mutation, saying what forces it to run at "
        "import time rather than in a fixture."
    )


#: One import-time write per way the audit can see one.
_ONE_OF_EACH = {
    "os.environ assignment": ('import os\nos.environ["A"] = "1"\n', "os.environ"),
    "os.environ delete": ('import os\ndel os.environ["A"]\n', "os.environ"),
    "os.environ mutator": ('import os\nos.environ.setdefault("A", "1")\n', "os.environ"),
    "os.putenv": ('import os\nos.putenv("A", "1")\n', "os.environ"),
    "os.unsetenv": ('import os\nos.unsetenv("A")\n', "os.environ"),
    "sys.path assignment": ("import sys\nsys.path = []\n", "sys.path"),
    "sys.path mutator": ('import sys\nsys.path.insert(0, "x")\n', "sys.path"),
    "sys.modules assignment": ('import sys\nsys.modules["m"] = None\n', "sys.modules"),
    "sys.modules mutator": ('import sys\nsys.modules.pop("m")\n', "sys.modules"),
    "socket opener": ("import socket\nsocket.socket()\n", "socket"),
    "port hold": ("hold_ports(1)\n", "socket"),
    "bound socket": ("bound_socket()\n", "socket"),
    "port reservation": ("reserved_port()\n", "socket"),
    "port reservations": ("reserved_ports(2)\n", "socket"),
}


@pytest.mark.parametrize("case", sorted(_ONE_OF_EACH))
def test_the_unparsed_skip_never_hides_a_detectable_write(case: str) -> None:
    """Every kind the AST check detects survives the token pre-filter.

    The whitelist test only parses modules that spell one of
    :data:`_ANY_KIND_TOKEN`'s identifiers; a detection added without its
    identifier would silently never run. This pins the two together.
    """
    source, kind = _ONE_OF_EACH[case]
    assert kind in import_time_mutations(source)


def test_an_unlisted_import_time_port_hold_is_flagged(tmp_path: Path) -> None:
    """A module that holds a port while it is imported fails the audit."""
    planted = tmp_path / "planted" / "test_planted.py"
    planted.parent.mkdir()
    planted.write_text(
        "from osprey_connectors_tests._harness._ports import hold_ports\n\nPORTS = hold_ports(1)\n"
    )

    assert _unlisted(import_time_sites((tmp_path,), tmp_path)) == {
        "planted/test_planted.py": ["socket"]
    }
