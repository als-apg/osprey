"""Shared fixtures for the ``osprey`` CLI test suite.

CLI tests drive Click commands in-process through ``CliRunner``, so whatever a
command does to process-global state happens inside the pytest process itself.
The guards here keep that blast radius contained.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterable, Iterator
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from rich.console import Console
from rich.logging import RichHandler
from rich.text import Text

# The gold-standard three-zone deployment repo, re-exported so every lifecycle
# test under tests/cli/ can ask for it by name. Defined in tests/fixtures/ with
# the exemplar content it materializes.
from tests._builds import Restorable
from tests.fixtures.lifecycle_repo import (  # noqa: F401
    lifecycle_repo,
    lifecycle_repo_factory,
)


@pytest.fixture(autouse=True)
def _guard_os_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn an in-process ``os._exit`` into an ordinary test failure.

    Leak guarded: ``osprey health`` falls back to ``os._exit`` when a sync check
    was abandoned after a timeout (``src/osprey/cli/health_cmd.py:320-326``),
    because a normal ``sys.exit`` can wedge on interpreter teardown with a
    daemon thread still running. Under an in-process ``CliRunner`` invocation
    that call terminates pytest itself; under xdist it kills the whole worker
    and every test still queued on it, surfacing as a crashed node rather than
    a failing test. Raising instead keeps the failure attributable.

    The real daemon-thread/``os._exit`` guarantee is pinned by the
    real-subprocess no-hang test in ``test_health_cmd.py``, which is unaffected:
    this patch lives in the parent process, not the child's.
    """

    def _raise(code: int) -> None:
        raise AssertionError(f"os._exit({code}) called in-process")

    monkeypatch.setattr(os, "_exit", _raise)


@pytest.fixture(autouse=True)
def _no_host_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the host launchers from starting a real agent record.

    Leak guarded: ``osprey web``, ``chat`` and ``query`` hold a lease on the
    host-local agent record for their lifetime, starting an ``osprey
    agent-record serve`` process when none answers. Under an in-process
    ``CliRunner`` that process would outlive the test. The launchers reach the
    record only through ``provider_env.host_record_launch`` (and the detached
    web parent through ``host.host_record_refusal``), so both are replaced with
    "no record needed". A test about the record itself imports the real ones at
    module scope (collection runs before this patch) and puts them back.
    """
    from osprey.agent_record import host
    from osprey.agent_runner import provider_env

    @contextlib.contextmanager
    def _no_record(*_args: object, **_kwargs: object) -> Iterator[None]:
        yield None

    monkeypatch.setattr(provider_env, "host_record_launch", _no_record)
    monkeypatch.setattr(host, "host_record_refusal", lambda *_args, **_kwargs: None)


@pytest.fixture(autouse=True)
def every_started_service_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer "every service is running" for the check a returned start makes.

    The tests here fake ``subprocess.run`` to answer compose, and the check's
    container listing goes through the same call, so it would read an answer
    meant for compose as an empty host. The real check is tested in
    ``tests/deployment/test_services_running_after_start.py``, which imports it
    at module scope (collection runs before this patch) and puts it back.
    """
    monkeypatch.setattr(
        "osprey.deployment.container_lifecycle._refuse_services_not_running",
        lambda *_args, **_kwargs: None,
    )


@pytest.fixture(autouse=True)
def _empty_host_after_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer "nothing survived" for the sweep ``osprey init --reset`` runs after a reset.

    Leak guarded: the sweep (``init_cmd._surviving_project_resources``) builds a
    real ``RuntimeProbe`` and lists the containers and volumes on the host, so
    an in-process ``init --reset`` reads whatever the machine running the tests
    holds, and a fake ``subprocess.run`` another test left in reach answers it.
    No CLI test lists the host; a test about a surviving resource states its own
    answer over this one.
    """
    monkeypatch.setattr(
        "osprey.cli.init_cmd._surviving_project_resources", lambda runtime, project: []
    )


@pytest.fixture(autouse=True)
def _neutral_color_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip color-forcing variables from the environment CLI tests run under.

    Rich and Click honor ``FORCE_COLOR``/``CLICOLOR_FORCE`` as documented
    opt-ins, so a developer exporting either gets ANSI escapes inside
    ``CliRunner`` captures. ``NO_COLOR`` is left alone so command-level tests
    still catch code that fails to honor the opt-out; test consoles that
    specifically assert terminal styling override it locally.
    """
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)


@pytest.fixture(scope="session")
def _stock_built_exemplar(tmp_path_factory: pytest.TempPathFactory) -> Restorable:
    """The stock exemplar after one in-process build, made once per worker."""
    from tests.cli._lifecycle_build import invoke_build_in
    from tests.fixtures.lifecycle_repo import (
        EXEMPLAR_DIRNAME,
        build_exemplar_repo,
        preserved_environ,
    )

    def make(parent: Path) -> tuple[Path, object]:
        repo = build_exemplar_repo(parent / EXEMPLAR_DIRNAME)
        with preserved_environ():
            result = invoke_build_in(repo)
        assert result.exit_code == 0, result.output
        return repo, result

    return Restorable(tmp_path_factory.mktemp("stock-exemplar"), make)


@pytest.fixture
def built_lifecycle_repo(_stock_built_exemplar: Restorable) -> Path:
    """``lifecycle_repo`` after one ``osprey build --skip-deps --skip-lifecycle``.

    For a test whose first step is that build: it starts from the build's
    result, put back pristine for it, without paying for the build. The repo
    is the stock exemplar, built from its own directory with no ``.env``, and
    it lives at one path per worker, not under the test's ``tmp_path`` (see
    :class:`tests._builds.Restorable` for why). A test that varies the repo or
    the flags before its first build, or whose subject is that build, builds
    its own ``lifecycle_repo``.
    """
    return _stock_built_exemplar.restore()


@pytest.fixture
def runner() -> CliRunner:
    """A Click runner for driving a command in-process."""
    return CliRunner()


@pytest.fixture(autouse=True)
def restore_installed_reporter() -> Iterator[None]:
    """Leave the phase-reporter singleton exactly as the test found it.

    The restore goes through ``install_reporter``, which quiesces the reporter
    the test left installed, so its region and monitor thread stop with it.

    Autouse because the snapshot has to come first. pytest sets autouse
    fixtures up before every requested one, so ``original`` is the reporter
    from before the test's own fixtures ran. Requested instead, through a
    module's ``pytestmark``, it would set up after a fixture the test names in
    its own ``usefixtures`` mark, snapshot the reporter that fixture
    installed, and put it back afterwards. A ``LiveReporter`` left that way
    keeps the log handler's console borrowed, and every later test on the
    worker that reads the terminal sees nothing.
    """
    from osprey.cli.phase_reporter import current_reporter, install_reporter

    original = current_reporter()
    yield
    install_reporter(original)


@pytest.fixture
def parked_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Park the phase reporter's monitor tick, so only the tests about it feel it.

    A reporter that is rendering, or watching a build, runs a real monitor
    thread on the real clock, while these tests drive the region by hand or feed
    the model scripted timestamps. One tick landing mid-test repaints the region
    (writing cursor control into the buffer the assertions read), or marks every
    service as beaten at "seconds since boot", and silences the assertions after
    it. The tests that exercise the thread install an interval of their own.
    """
    from osprey.cli import phase_reporter

    monkeypatch.setattr(phase_reporter, "_MONITOR_INTERVAL", 3600.0)


@pytest.fixture
def empty_ledger() -> Iterator[None]:
    """Start and leave the test with no collected ledger rows."""
    from osprey.cli import output

    output.clear_ledger()
    yield
    output.clear_ledger()


@pytest.fixture
def container_runtime_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the container-runtime preflight without consulting the host.

    ``init --reset``/``--up`` and the lifecycle verbs are refused up front when
    no container runtime answers, which is the right behaviour and the wrong
    dependency for a unit test: left unstubbed these tests pass on a
    developer's machine with Docker Desktop open and fail on a CI runner that
    has no daemon, which is a property of the runner rather than of the verb.

    Patched on ``runtime_helper`` itself because that is where the preflight
    reads it from, at call time. The other callers of this function bind it at
    import into their own modules, so this reaches exactly the one check these
    tests need to get past and none of theirs. A test about the preflight
    patches it back down in its body, where it wins over this.
    """
    monkeypatch.setattr(
        "osprey.deployment.runtime_helper.verify_runtime_is_running",
        lambda config=None, **_: (True, ""),
    )


@pytest.fixture
def fake_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A preset directory the test owns, replacing the bundled one."""
    from osprey.cli import build_profile_presets

    presets = tmp_path / "presets"
    presets.mkdir()
    monkeypatch.setattr(build_profile_presets, "_presets_dir", lambda: presets)
    return presets


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect ``Path.home()`` and ``$HOME`` to a tmp directory.

    Leak guarded: CLI code that writes under the home directory (template
    scaffolding, hook registration) would otherwise touch the
    developer's real ``~``. Patching the method on ``Path`` is required because
    callers use ``Path.home()`` directly; ``$HOME`` is patched alongside it for
    subprocess-style code paths that read the environment instead.

    Returns:
        The tmp directory standing in for ``$HOME``.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: home)
    return home


# ===================================================================
# Terminal probe — what the operator's terminal actually shows
# ===================================================================


class _ProbeRecordSink(logging.Handler):
    """Every record the loggers emitted, captured before any handler filter."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class TerminalProbe:
    """Both halves of a rendering question: what was painted, what was emitted.

    ``rendered_text`` is what the root ``RichHandler`` actually painted — the
    operator's terminal, after the altitude gate
    (``osprey.cli.altitude``) has had its say. ``records`` is the raw record
    stream reaching the root logger, which the gate never touches: it is a
    handler filter, so a record it drops is still emitted and still observable.
    Holding the two side by side is the only way to state the honest form of an
    altitude claim — *this fact no longer clutters the terminal, and nothing was
    lost.*

    Attributes:
        console: The Rich console the handler paints through, writing into an
            in-memory buffer.
    """

    def __init__(self, console: Console, buffer: StringIO, sink: _ProbeRecordSink) -> None:
        self.console = console
        self._buffer = buffer
        self._sink = sink

    @property
    def styled_text(self) -> str:
        """Painted output with its ANSI escape sequences intact.

        Use for style assertions (``"\\x1b[1m" in probe.styled_text``); use
        :attr:`rendered_text` for anything about the words themselves.
        """
        return self._buffer.getvalue()

    @property
    def rendered_text(self) -> str:
        """Painted output as plain text, ANSI escape sequences removed.

        The needle surface: ``assert "the fact" in probe.rendered_text``. Lines
        are padded out to the console width, so prefer substring checks or
        :attr:`lines` over comparing a whole line for equality.
        """
        return Text.from_ansi(self.styled_text).plain

    @property
    def lines(self) -> list[str]:
        """:attr:`rendered_text` split into lines, each right-stripped."""
        return [line.rstrip() for line in self.rendered_text.splitlines()]

    @property
    def records(self) -> list[logging.LogRecord]:
        """Every record that reached the root logger, in emission order."""
        return list(self._sink.records)

    @property
    def messages(self) -> list[str]:
        """The formatted message of every captured record."""
        return [record.getMessage() for record in self._sink.records]

    def arm(self) -> RichHandler:
        """Point the current root ``RichHandler`` at the probe console again.

        Only needed by a test that installs logging itself in a way the fixture
        cannot intercept — the fixture already covers the ordinary paths
        (a handler that existed beforehand, ``configure_logging()`` called from
        the test body, and the CLI's own ``set_handler_console()``).

        Returns:
            The handler now painting into the probe buffer.
        """
        handler = _first_rich_handler()
        if handler is None:
            handler = _build_probe_handler(self.console)
            logging.getLogger().addHandler(handler)
        else:
            handler.console = self.console
        return handler

    def clear(self) -> None:
        """Drop everything captured so far, painted and emitted alike."""
        self._buffer.seek(0)
        self._buffer.truncate(0)
        self._sink.records.clear()


def _first_rich_handler() -> RichHandler | None:
    """The root handler the CLI configures and gates, or None if there is none.

    Same predicate ``configure_logging``, ``set_handler_console`` and
    ``osprey.cli.altitude`` use, so all four agree on which handler is *the*
    handler.
    """
    for handler in logging.getLogger().handlers:
        if isinstance(handler, RichHandler):
            return handler
    return None


def _build_probe_handler(console: Console) -> RichHandler:
    """A stand-in for the handler ``configure_logging()`` would have installed.

    Mirrors ``osprey_connectors.logger._build_rich_handler``'s secure defaults
    without its config lookup, which would pull the config machinery — and its
    ``.env`` load — into a fixture.
    """
    return RichHandler(
        console=console,
        rich_tracebacks=True,
        markup=True,
        show_path=False,
        show_time=True,
        show_level=True,
        tracebacks_show_locals=False,
    )


@pytest.fixture
def terminal_probe(
    monkeypatch: pytest.MonkeyPatch,
    restore_root_logging: None,  # noqa: ARG001 - takes this probe's root-logger handler back off
) -> Iterator[TerminalProbe]:
    """Capture what the terminal shows *and* what the loggers emitted.

    The instrument for altitude and promotion claims. The gate the CLI installs
    is a filter on the root ``RichHandler``, so a record it drops still reaches
    every record-level observer — ``caplog``, a record sink, ``debug_probe``.
    Those instruments structurally cannot see a handler gate; this one can,
    because it owns the console the handler paints through.

    Which instrument to reach for:

    * **This fixture** for anything about the *rendered* terminal: a promoted
      fact appearing in the default view, its old log form no longer appearing,
      or a WARNING still getting through. Both halves of that claim come from
      one object, so the "and nothing was lost" half cannot be forgotten.
    * **``debug_probe``** (``tests/cli/test_lifecycle_phases.py``) for anything
      about *emission* alone: whether a demoted call site logs at all under the
      level a flag chose. It emits from inside a running verb and reads the
      level the group callback applied, which is a different link in the chain
      from what the handler paints.
    * **``caplog``** stays fine for ordinary "was this logged, with what
      message" assertions that make no claim about the terminal.

    Console settings, and what they let you assert:

    * ``width=100`` — a fixed width, so wrapping is reproducible across
      machines. Long facts do wrap; assert on a distinctive fragment.
    * ``force_terminal=True`` with the CLI's own theme — the handler paints
      exactly the styled output a real terminal gets, theme style names
      (``[success]``, ``[warning]``…) resolve instead of raising, and
      :attr:`~TerminalProbe.styled_text` exposes the escape sequences. Plain
      assertions stay safe because :attr:`~TerminalProbe.rendered_text` strips
      them back off.

    Interplay with a CLI invocation:

        def test_the_fact_is_in_the_default_view(terminal_probe, monkeypatch):
            # The group callback loads an ancestor .env straight into os.environ.
            monkeypatch.setattr(
                "osprey_connectors.config.load_project_dotenv", lambda *a, **k: None
            )
            result = CliRunner().invoke(cli, ["up"])

            assert "deployment is browse-only" in result.output       # printed
            assert "browse-only" not in terminal_probe.rendered_text  # not logged
            assert any("browse-only" in m for m in terminal_probe.messages)

    The CLI points the handler at its own stderr console; the fixture wraps
    ``set_handler_console`` so the probe console wins instead, for the whole
    run rather than only afterwards. That splits the two streams cleanly:
    printed output (echo-class ``report()``/``section()`` lines) lands in
    ``CliRunner``'s ``result.output``, while anything the *logging* path painted
    lands in ``rendered_text``. Invoking the CLI before or after asking for the
    probe both work.

    Note:
        A mounted live region borrows the handler's console and restores it by
        identity (``PhaseReporter._borrow_log_console()``), so records logged
        while a progress display is up are painted by the reporter, not here.
        That is the production behaviour, not a fixture artefact.

    Note:
        The root logger's level is left alone. A DEBUG record under a default
        (INFO) run is therefore absent from ``records`` too — which is the
        truth about that run, and what makes a real demotion detectable.

    Yields:
        The :class:`TerminalProbe` for the test body.
    """
    # Imported here, not at module scope: a conftest import runs for every test
    # under tests/cli/, and the theme module pulls in the CLI package.
    from osprey.cli.styles import osprey_theme

    buffer = StringIO()
    console = Console(
        file=buffer,
        width=100,
        force_terminal=True,
        color_system="truecolor",
        no_color=False,
        legacy_windows=False,
        theme=osprey_theme,
    )

    root = logging.getLogger()
    sink = _ProbeRecordSink()
    root.addHandler(sink)

    existing = _first_rich_handler()
    previous_console = existing.console if existing is not None else None
    if existing is not None:
        existing.console = console
        probe_handler = existing
        probe_owns_handler = False
    else:
        # Installed up front so a later ``configure_logging()`` — which only
        # adds a handler when the root logger has no RichHandler — keeps this
        # one instead of building a stderr console the probe cannot see.
        probe_handler = _build_probe_handler(console)
        root.addHandler(probe_handler)
        probe_owns_handler = True

    import osprey_connectors.logger as logger_mod

    real_set_handler_console = logger_mod.set_handler_console

    def _set_probe_console(_console: Console) -> RichHandler | None:
        """Redirect the caller's console to the probe's, then behave normally."""
        handler: RichHandler | None = real_set_handler_console(console)
        return handler

    monkeypatch.setattr(logger_mod, "set_handler_console", _set_probe_console)

    try:
        yield TerminalProbe(console, buffer, sink)
    finally:
        root.removeHandler(sink)
        if probe_owns_handler:
            root.removeHandler(probe_handler)
        elif previous_console is not None:
            probe_handler.console = previous_console


#: Under xdist, the file in the run's shared base temp directory that names the
#: exemplar built from outside and holds what that build said and reported.
_OUTSIDE_EXEMPLAR_BUILD_RECORD = "built-exemplar-from-outside.pickle"


class _EveryRecord(logging.Handler):
    """The level and message of every record emitted while it is attached."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append((record.levelno, record.getMessage()))


def _build_exemplar_from_outside(outside: Path) -> dict[str, Any]:
    """Build the stock exemplar under *outside*, from *outside*, keeping what the build did."""
    from osprey.cli import build_cmd
    from tests.cli._lifecycle_build import invoke_build
    from tests.fixtures.lifecycle_repo import (
        EXEMPLAR_DIRNAME,
        build_exemplar_repo,
        preserved_environ,
    )

    repo = build_exemplar_repo(outside / "deployments" / EXEMPLAR_DIRNAME)
    panel_reports: list[tuple[Path, list[Path], bool]] = []
    report = build_cmd._report_panels_not_served

    def reported(stage: Path, renders: Iterable[Path]) -> None:
        listed = list(renders)
        panel_reports.append((stage, listed, (stage / "config.yml").is_file()))
        report(stage, listed)

    records = _EveryRecord()
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(records)
    root.setLevel(logging.DEBUG)
    try:
        with pytest.MonkeyPatch.context() as patch, preserved_environ():
            patch.setattr(build_cmd, "_report_panels_not_served", reported)
            patch.chdir(outside)
            result = invoke_build(repo)
    finally:
        root.removeHandler(records)
        root.setLevel(previous_level)
    assert result.exit_code == 0, result.output
    return {
        "repo": repo,
        "output": result.output,
        "log": records.messages,
        "panel_reports": panel_reports,
    }


@pytest.fixture(scope="session")
def exemplar_built_from_outside(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The stock exemplar, built once per run from a working directory outside it.

    Tests read it and never write to it. ``repo`` is the built repo, ``output``
    what the build printed, ``log`` the level and message of every record it
    emitted, and ``panel_reports`` each call it made to its report of the panels
    not served: the staged render, the login renders it was handed, and whether
    the staged render held its ``config.yml`` at that moment. Under xdist the
    workers share the one build, as they share ``built_demo``.
    """
    from tests._builds import _built_once

    built: dict[str, Any] = _built_once(
        tmp_path_factory,
        "built-exemplar-from-outside",
        _OUTSIDE_EXEMPLAR_BUILD_RECORD,
        _build_exemplar_from_outside,
    )
    return built


@pytest.fixture(scope="session")
def built_knob_exemplar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The exemplar with the ``knob`` application, built once per run.

    The application carries two agents and a skill, and the host profile and
    one login pin an agent's model (``tests.cli.test_app_agents_build._knob_repo``).
    Tests read it and never write to it. Outside xdist the session builds it;
    under xdist the workers share one build in the run's base temp directory.
    """
    from tests._builds import _built_once
    from tests.cli.test_app_agents_build import _knob_repo

    repo: Path = _built_once(
        tmp_path_factory, "built-knob-exemplar", "built-knob-exemplar.pickle", _knob_repo
    )
    return repo
