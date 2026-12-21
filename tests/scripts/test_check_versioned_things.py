"""The ledger of everything versioned holds to the code, and its docs table is current.

The checker is ``scripts/check_versioned_things.py``. The real ledger is checked
as it stands; the failure cases point ``REPO_ROOT``, ``SOURCE`` and ``INCLUDE``
at a small repository under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import docutils.core
import docutils.utils
import pytest

from tests._by_path import load_module

REPO_ROOT = Path(__file__).resolve().parents[2]
checker = load_module("check_versioned_things", REPO_ROOT / "scripts" / "check_versioned_things.py")

#: Every value in the versioned-numbers inventory, the two format stamps, and
#: the facility.json readers' contract.
EXPECTED_ROWS = frozenset(
    {
        # format stamps
        "deployment-format",
        "facility-format",
        # facility-authored
        "profile-requires-osprey-version",
        "facility-source-header",
        "fixes-header",
        "okf-version",
        "app-contract",
        "panel-manifest-version",
        # build-written
        "deployment-manifest-schema",
        "facility-json-schema",
        "simulator-served-models-schema",
        "simulator-addresses-schema",
        "simulator-variables-schema",
        "simulator-variables-also-read",
        "simulator-seeds-schema",
        "simulator-seeds-arrays-schema",
        "simulator-scenarios-schema",
        "follows-schema",
        "facility-facts-schema",
        "channel-finder-view-schema",
        "bluesky-devices-schema",
        "limits-version",
        "mml-rows-schema",
        "mml-config-schema",
        "mml-record-format",
        "mml-state-format",
        "channel-finder-graph-index-schema",
        "panels-emit-format",
        "screen-ir-version",
        "settings-sources-schema",
        "build-pieces-record-schema",
        "env-chain-state-version",
        # host state
        "archiver-seed-schema",
        "control-context-schema",
        "session-hold-schema",
        "write-authorization-schema",
        "settings-changes-schema",
        "channel-directory-fleet-memory",
        "channel-finder-feedback-store",
        "channel-finder-pending-store",
        "store-index-version",
        "auth-session-payload",
        "auth-revocation-file",
        "ariel-qmd-watermark-format",
        "ariel-qmd-renderer",
        "ariel-qmd-export-format",
        "optimizer-hidden-runs",
        "web-terminal-layout",
        "scenario-sessions-version",
        "notes-meta-version",
        "va-put-record-version",
        "lattice-result-schema",
        "lattice-job-schema",
        "dock-workspace-store",
        "sidebar-groups-model",
        "palette-recent-key",
        "tour-dismiss-key",
        "login-nudge-dismiss-key",
        # framework and external
        "connectors-ipc-protocol",
        "frame-params-contract",
        "header-contrib-contract",
        "canopy-library-report",
        "canopy-push-format",
        "connectors-v1-contract-tag",
        "mml-exporter-version",
        "teams-file-card-version",
        "qmd-mcp-protocol",
    }
)

LEDGER = """\
rows:
  - name: widget-format
    value: 3
    written_by: build
    defined: {file: src/pkg/widget.py, constant: WIDGET_VERSION}
    readers: the widget reader
    mismatch: refuse
    mirrors:
      - {file: src/pkg/hook.py, constant: WIDGET_VERSION}
      - {file: src/pkg/panel.js, pattern: 'widget-v(\\d+)'}
  - name: stamp
    value: 2
    written_by: stamp
    defined: {entries: entries, row: deployment}
    readers: the check
    mismatch: upgrade
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A small repository the ledger above holds to, with a current include."""
    files = {
        "src/pkg/widget.py": "WIDGET_VERSION = 3\n",
        "src/pkg/hook.py": "WIDGET_VERSION = 3\n",
        "src/pkg/panel.js": "const KEY = 'widget-v3';\n",
        "docs/versioned-things.yml": LEDGER,
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    for folder in ("001-first", "002-second"):
        (tmp_path / "entries" / folder).mkdir(parents=True)
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "SOURCE", tmp_path / "docs" / "versioned-things.yml")
    monkeypatch.setattr(checker, "INCLUDE", tmp_path / "docs" / "_versioned-things.rst.inc")
    checker.write()
    assert checker.check() == []
    return tmp_path


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_the_real_ledger_holds(capsys):
    assert checker.main(["check"]) == 0, capsys.readouterr().err


def test_the_real_ledger_holds_every_inventory_row():
    names = [row["name"] for row in checker.load_rows()]
    assert len(names) == len(set(names))
    assert set(names) == EXPECTED_ROWS


def test_a_changed_value_fails_naming_the_row(repo):
    _edit(repo / "src/pkg/widget.py", "= 3", "= 4")
    _edit(repo / "src/pkg/hook.py", "= 3", "= 4")
    _edit(repo / "src/pkg/panel.js", "v3", "v4")
    errors = checker.check()
    assert len(errors) == 3
    assert all(error.startswith("row widget-format:") for error in errors)
    assert "src/pkg/widget.py WIDGET_VERSION is 4, the ledger says 3" in errors[0]


def test_a_new_ledger_entry_is_drift_of_the_stamp_row(repo):
    (repo / "entries" / "003-third").mkdir()
    assert checker.check() == [
        "row stamp: entries/ (the deployment ledger) is 3, the ledger says 2"
    ]


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [("src/pkg/hook.py", "= 3", "= 4"), ("src/pkg/panel.js", "v3", "v4")],
)
def test_a_changed_mirror_fails_naming_the_row_and_the_mirror(repo, path, old, new):
    _edit(repo / path, old, new)
    errors = checker.check()
    assert len(errors) == 1
    assert errors[0].startswith("row widget-format: mirror ")
    assert path in errors[0]


def test_a_stale_include_fails(repo):
    _edit(repo / "docs/versioned-things.yml", "readers: the widget reader", "readers: the gadget")
    assert checker.check() == [
        "docs/_versioned-things.rst.inc is stale: run scripts/check_versioned_things.py write"
    ]
    assert checker.main(["check"]) == 1


def test_an_unlisted_same_named_assignment_fails(repo):
    (repo / "src/pkg/other.py").write_text("WIDGET_VERSION = 'unrelated'\n", encoding="utf-8")
    errors = checker.check()
    assert len(errors) == 1
    assert errors[0].startswith("row widget-format: src/pkg/other.py assigns WIDGET_VERSION")


def test_a_same_named_assignment_under_not_mirrors_passes(repo):
    (repo / "src/pkg/other.py").write_text("WIDGET_VERSION = 'unrelated'\n", encoding="utf-8")
    _edit(
        repo / "docs/versioned-things.yml",
        "    mismatch: refuse\n",
        "    mismatch: refuse\n    not_mirrors:\n      src/pkg/other.py: an unrelated name\n",
    )
    checker.write()
    assert checker.check() == []


def test_a_not_mirrors_path_that_assigns_nothing_fails(repo):
    _edit(
        repo / "docs/versioned-things.yml",
        "    mismatch: refuse\n",
        "    mismatch: refuse\n    not_mirrors:\n      src/pkg/gone.py: removed long ago\n",
    )
    checker.write()
    (errors,) = checker.check()
    assert errors.startswith("row widget-format: not_mirrors lists src/pkg/gone.py")


def test_an_unchecked_row_needs_only_its_place(repo):
    (repo / "src/pkg/shape.py").write_text(
        "import re\n_SHAPE = re.compile(r'^x/[0-9]+$')\n", encoding="utf-8"
    )
    ledger = repo / "docs/versioned-things.yml"
    ledger.write_text(
        ledger.read_text(encoding="utf-8") + "  - name: shape\n"
        "    value: null\n"
        "    unchecked: the number is never read\n"
        "    written_by: facility\n"
        "    defined: {file: src/pkg/shape.py, constant: _SHAPE}\n"
        "    readers: the reader\n"
        "    mismatch: refuse\n",
        encoding="utf-8",
    )
    checker.write()
    assert checker.check() == []
    _edit(repo / "src/pkg/shape.py", "_SHAPE =", "_FORM =")
    (error,) = checker.check()
    assert error.startswith("row shape: defining place unreadable")


def test_a_null_value_without_a_reason_is_refused(repo):
    _edit(repo / "docs/versioned-things.yml", "value: 3", "value: null")
    (error,) = checker.check()
    assert "unchecked" in error


def test_the_include_parses_with_docutils_warnings_as_errors():
    text = checker.INCLUDE.read_text(encoding="utf-8")
    docutils.core.publish_doctree(
        text, settings_overrides={"report_level": 2, "halt_level": 2, "warning_stream": False}
    )
    assert text == checker.render(checker.load_rows())


def test_a_cell_that_cannot_be_an_inline_literal_is_refused():
    with pytest.raises(checker.LedgerError):
        checker._cell("two ``ticks``")
    with pytest.raises(docutils.utils.SystemMessage):
        docutils.core.publish_doctree(
            "* - ``broken\n",
            settings_overrides={"report_level": 2, "halt_level": 2, "warning_stream": False},
        )
