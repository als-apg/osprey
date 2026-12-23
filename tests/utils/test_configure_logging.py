"""Tests for ``configure_logging()`` — the explicit entry-point logging setup.

The contract under test: idempotent, strictly additive (never removes handlers
it did not install), routes records to stderr, and quiets chatty third-party
loggers.
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import threading

import pytest
from rich.console import Console
from rich.logging import RichHandler

import osprey
import osprey_connectors.logger
from osprey_connectors.logger import (
    _QUIET_THIRD_PARTY_LOGGERS,
    _build_rich_handler,
    configure_logging,
    get_logger,
    set_handler_console,
)


@pytest.fixture(autouse=True)
def restore_root_logging():
    """Isolate every test from the process-wide root logger.

    ``configure_logging()`` mutates global state that no test owns: the root
    logger's level and handler list, plus the levels of the third-party loggers
    it quiets. Left unrestored, an installed ``RichHandler`` would swallow the
    next test's ``caplog`` expectations and the raised third-party levels would
    silence log assertions in unrelated files.

    Whatever ran earlier in the process may itself have left a ``RichHandler``
    on the root logger, so the pre-``yield`` reset strips those too — otherwise
    the additive skip-if-present branch would hide the installation under test.
    """
    root = logging.getLogger()
    saved_level = root.level
    saved_handlers = list(root.handlers)
    saved_lib_levels = {name: logging.getLogger(name).level for name in _QUIET_THIRD_PARTY_LOGGERS}

    def restore(*, strip_rich: bool = False) -> None:
        root.setLevel(saved_level)
        root.handlers[:] = [
            h for h in saved_handlers if not (strip_rich and isinstance(h, RichHandler))
        ]
        for name, level in saved_lib_levels.items():
            logging.getLogger(name).setLevel(level)

    restore(strip_rich=True)
    yield
    restore()


def _rich_handlers() -> list[RichHandler]:
    return [h for h in logging.getLogger().handlers if isinstance(h, RichHandler)]


class TestHandlerInstallation:
    def test_installs_a_stderr_rich_handler(self):
        configure_logging()

        handlers = _rich_handlers()
        assert len(handlers) == 1
        assert handlers[0].console.stderr is True

    def test_is_idempotent(self):
        configure_logging()
        configure_logging()
        configure_logging()

        assert len(_rich_handlers()) == 1

    def test_does_not_replace_a_pre_existing_rich_handler(self):
        preexisting = RichHandler(console=Console(stderr=True))
        logging.getLogger().addHandler(preexisting)

        configure_logging()

        assert _rich_handlers() == [preexisting]

    def test_sets_the_root_level(self):
        configure_logging(logging.DEBUG)
        assert logging.getLogger().level == logging.DEBUG

        configure_logging(logging.WARNING)
        assert logging.getLogger().level == logging.WARNING

    def test_survives_an_unavailable_config_system(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("config unavailable")

        monkeypatch.setattr("osprey_connectors.logger.get_config_value", boom)

        configure_logging()

        assert len(_rich_handlers()) == 1


def _render_root(root, *, rich_tracebacks: bool):
    """A directory whose render is ``build/config.yml``, as a deployed terminal's is."""
    (root / "build").mkdir(parents=True)
    config = root / "build" / "config.yml"
    config.write_text(f"logging:\n  rich_tracebacks: {str(rich_tracebacks).lower()}\n")
    return config


def _render_logging(root, body: str):
    """A render under ``root`` whose ``logging:`` section is ``body`` (indented lines)."""
    (root / "build").mkdir(parents=True)
    config = root / "build" / "config.yml"
    config.write_text("logging:\n" + body)
    return config


class _Collected(logging.Handler):
    """Keeps every record logged on the thread that made it.

    ``configure_logging()`` warns on its caller's thread. An earlier test's background
    thread may still log to the root, such as a server launcher waiting for a held port.
    """

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self._thread:
            self.records.append(record)


class TestLoggingSettingsFollowTheConfig:
    """The handler reads the config this process resolves, and says so when it cannot."""

    @pytest.fixture(autouse=True)
    def _no_ambient_config(self, monkeypatch):
        for name in ("OSPREY_CONFIG", "CONFIG_FILE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(
            osprey_connectors.logger, "_settings_warning_given", False, raising=False
        )

    @pytest.fixture
    def collected(self):
        handler = _Collected()
        logging.getLogger().addHandler(handler)
        return handler

    def test_a_render_root_with_build_config_is_honoured(self, tmp_path, monkeypatch):
        _render_root(tmp_path, rich_tracebacks=False)
        monkeypatch.chdir(tmp_path)

        configure_logging()

        assert _rich_handlers()[0].rich_tracebacks is False

    def test_a_later_call_applies_the_config_the_process_has_since_resolved(
        self, tmp_path, monkeypatch
    ):
        """An entry point configures logging before it knows its deployment; once
        it has published the render, a second call applies that render's settings
        to the handler already installed."""
        config = _render_root(tmp_path / "repo", rich_tracebacks=False)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        configure_logging()
        (handler,) = _rich_handlers()
        assert handler.rich_tracebacks is True

        monkeypatch.setenv("OSPREY_CONFIG", str(config))
        configure_logging()

        assert _rich_handlers() == [handler]
        assert handler.rich_tracebacks is False

    def test_a_handler_someone_else_installed_keeps_its_settings(self, tmp_path, monkeypatch):
        _render_root(tmp_path, rich_tracebacks=False)
        monkeypatch.chdir(tmp_path)
        foreign = RichHandler(rich_tracebacks=True)
        logging.getLogger().addHandler(foreign)

        configure_logging()

        assert foreign.rich_tracebacks is True

    def test_settings_that_cannot_be_read_are_warned_about_once(self, monkeypatch, collected):
        def boom(*args, **kwargs):
            raise RuntimeError("config unavailable")

        monkeypatch.setattr("osprey_connectors.logger.get_config_value", boom)

        configure_logging()
        configure_logging()

        warnings = [r for r in collected.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "RuntimeError: config unavailable" in warnings[0].getMessage()
        assert _rich_handlers()[0].rich_tracebacks is True

    def test_switches_spelled_off_as_text_read_as_off(self, tmp_path, monkeypatch):
        """A quoted ``"false"`` or a ``${VAR:-false}`` reaches the reader as text;
        ``bool("false")`` would turn traceback locals ON."""
        monkeypatch.delenv("OSPREY_TEST_UNSET_SHOW_PATHS", raising=False)
        _render_logging(
            tmp_path,
            '  rich_tracebacks: "false"\n'
            '  show_traceback_locals: "false"\n'
            '  show_full_paths: "${OSPREY_TEST_UNSET_SHOW_PATHS:-false}"\n',
        )
        monkeypatch.chdir(tmp_path)

        configure_logging()

        (handler,) = _rich_handlers()
        assert handler.rich_tracebacks is False
        assert handler.tracebacks_show_locals is False
        assert handler._log_render.show_path is False

    def test_switches_spelled_on_as_text_read_as_on(self, tmp_path, monkeypatch):
        _render_logging(
            tmp_path,
            '  rich_tracebacks: "yes"\n  show_traceback_locals: "true"\n  show_full_paths: "on"\n',
        )
        monkeypatch.chdir(tmp_path)

        configure_logging()

        (handler,) = _rich_handlers()
        assert handler.rich_tracebacks is True
        assert handler.tracebacks_show_locals is True
        assert handler._log_render.show_path is True

    def test_a_switch_spelling_neither_on_nor_off_falls_back_to_the_safe_defaults(
        self, tmp_path, monkeypatch, collected
    ):
        """Start-up does not fail over a logging key: the handler renders by the
        defaults, locals hidden and short paths, and the operator is told which key."""
        _render_logging(tmp_path, '  show_traceback_locals: "maybe"\n  show_full_paths: "true"\n')
        monkeypatch.chdir(tmp_path)

        configure_logging()

        (handler,) = _rich_handlers()
        assert handler.tracebacks_show_locals is False
        assert handler._log_render.show_path is False
        warnings = [r for r in collected.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "logging.show_traceback_locals" in warnings[0].getMessage()

    def test_absent_switches_keep_their_defaults(self, tmp_path, monkeypatch):
        _render_logging(tmp_path, "  level: INFO\n")
        monkeypatch.chdir(tmp_path)

        configure_logging()

        (handler,) = _rich_handlers()
        assert handler.rich_tracebacks is True
        assert handler.tracebacks_show_locals is False
        assert handler._log_render.show_path is False

    def test_a_named_config_that_does_not_exist_is_warned_about(
        self, tmp_path, monkeypatch, collected
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "missing.yml"))

        configure_logging()

        assert [r.levelno for r in collected.records] == [logging.WARNING]

    def test_a_directory_with_no_config_is_not_a_warning(self, tmp_path, monkeypatch, collected):
        """A command run outside any deployment has no settings to miss."""
        monkeypatch.chdir(tmp_path)

        configure_logging()

        assert collected.records == []
        assert _rich_handlers()[0].rich_tracebacks is True


class TestAdditiveSemantics:
    def test_foreign_handlers_survive(self):
        root = logging.getLogger()
        foreign = logging.NullHandler()
        root.addHandler(foreign)

        configure_logging()

        assert foreign in root.handlers

    def test_caplog_still_captures_after_configuration(self, caplog):
        """The regression this redesign exists to prevent."""
        with caplog.at_level(logging.INFO):
            configure_logging()
            logging.getLogger("osprey.test.caplog_survives").info("still captured")

        assert "still captured" in caplog.text


class TestGetLoggerPurity:
    """``get_logger()`` is a lookup, not a configuration call."""

    def test_installs_no_handler(self):
        root = logging.getLogger()
        before = list(root.handlers)

        get_logger("purity_check")

        assert root.handlers == before
        assert _rich_handlers() == []

    def test_does_not_change_the_root_level(self):
        root = logging.getLogger()
        root.setLevel(logging.CRITICAL)

        get_logger("purity_check")
        get_logger(name="purity_check_explicit", color="blue")

        assert root.level == logging.CRITICAL

    def test_leaves_caplog_capturing(self, caplog):
        with caplog.at_level(logging.INFO):
            logger = get_logger("purity_check")
            logger.info("captured without configuration")

        assert "captured without configuration" in caplog.text


class TestStreamRouting:
    def test_records_go_to_stderr_not_stdout(self, capsys):
        configure_logging()

        logging.getLogger("osprey.test.routing").info("stderr-routed-marker")

        captured = capsys.readouterr()
        assert "stderr-routed-marker" in captured.err
        assert captured.out == ""


class TestThirdPartyQuieting:
    def test_quiets_the_documented_loggers(self):
        for name in _QUIET_THIRD_PARTY_LOGGERS:
            logging.getLogger(name).setLevel(logging.DEBUG)

        configure_logging()

        for name in _QUIET_THIRD_PARTY_LOGGERS:
            assert logging.getLogger(name).level == logging.WARNING

    def test_get_logger_does_not_quiet_them(self):
        for name in _QUIET_THIRD_PARTY_LOGGERS:
            logging.getLogger(name).setLevel(logging.DEBUG)

        get_logger("purity_check")

        for name in _QUIET_THIRD_PARTY_LOGGERS:
            assert logging.getLogger(name).level == logging.DEBUG

    def test_quiet_list_matches_the_documented_set(self):
        assert set(_QUIET_THIRD_PARTY_LOGGERS) == {
            "httpx",
            "httpcore",
            "requests",
            "urllib3",
            "LiteLLM",
            "claude_agent_sdk",
        }


class TestPackageRootExport:
    """``osprey.configure_logging`` is exported, and resolving it stays lazy."""

    def test_export_is_the_same_function(self):
        assert osprey.configure_logging is osprey_connectors.logger.configure_logging

    def test_dir_advertises_the_export(self):
        # PEP 562 lazy attributes are invisible to the default dir(); the
        # module's __dir__ is what makes tab-completion find this one.
        assert "configure_logging" in dir(osprey)

    def test_bare_import_pulls_in_neither_rich_nor_the_logger_module(self):
        """``import osprey`` must stay cheap.

        The package resolves this export through ``__getattr__`` precisely so
        that importing the framework does not drag in rich and the config
        system. An eager ``from osprey_connectors.logger import configure_logging``
        in ``__init__.py`` would satisfy every other test in this file while
        silently undoing that.
        """
        probe = (
            "import sys; import osprey; "
            "print('rich' in sys.modules, 'osprey_connectors.logger' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )

        assert result.stdout.strip() == "False False", (
            f"bare `import osprey` should import neither rich nor "
            f"osprey_connectors.logger; got {result.stdout.strip()!r}"
        )


class TestInjectedHandlerConsole:
    """The handler's console is the CLI's to replace; nobody else's changes.

    ``configure_logging()`` serves entry points with no console of their own —
    MCP servers, bridges, services, and consumers of the connectors package
    outside this repo — so it keeps building the stderr console it always has.
    The CLI, which owns a themed terminal-sized stderr console already, points
    the installed handler at that one afterwards.
    """

    def test_no_argument_builds_the_documented_stderr_console(self):
        console = _build_rich_handler().console

        assert console.stderr is True
        assert console.is_terminal is True
        assert console.width == 120
        assert console.color_system == "truecolor"

    def test_an_injected_console_is_used_as_is(self):
        injected = Console(file=io.StringIO(), width=42)

        handler = _build_rich_handler(injected)

        assert handler.console is injected

    def test_set_handler_console_repoints_the_installed_handler(self):
        configure_logging()
        injected = Console(file=io.StringIO(), width=42)

        returned = set_handler_console(injected)

        assert returned is _rich_handlers()[0]
        assert returned.console is injected

    def test_repointing_is_repeatable_and_stacks_nothing(self):
        """15+ test files invoke the CLI more than once per process."""
        configure_logging()
        first = Console(file=io.StringIO(), width=42)
        second = Console(file=io.StringIO(), width=42)

        handler = set_handler_console(first)
        again = set_handler_console(second)
        configure_logging()

        assert again is handler
        assert _rich_handlers() == [handler]
        assert handler.console is second

    def test_records_render_through_the_injected_console(self):
        configure_logging()
        sink = io.StringIO()
        set_handler_console(Console(file=sink, width=100))

        logging.getLogger("osprey.test.injected_console").warning("injected-marker")

        assert "injected-marker" in sink.getvalue()

    def test_unconfigured_logging_has_no_handler_to_repoint(self):
        assert set_handler_console(Console(file=io.StringIO())) is None


class TestAcceptedStdoutLimitation:
    """A foreign stdout ``RichHandler`` defeats stderr routing — accepted.

    ``configure_logging()`` installs nothing when the root logger already has a
    ``RichHandler``, whatever stream that handler writes to. So a host process
    that installed its own stdout ``RichHandler`` before calling us keeps it,
    and Osprey's records follow it onto stdout.

    This is the deliberate trade, not an oversight: the same
    add-only-if-absent rule is what stops Osprey from evicting handlers it does
    not own — ``caplog``'s among them — which is the leak this guard exists to
    prevent. Nothing in the codebase installs a stdout ``RichHandler``
    (there is no ``redirect_logging_to_stderr()``), so the case is
    hypothetical here. It is pinned rather than described so that changing the
    guard's semantics in EITHER direction fails loudly instead of quietly
    altering where log bytes land.
    """

    def test_a_foreign_stdout_handler_is_kept_and_stdout_is_not_protected(self, capsys):
        foreign = RichHandler(console=Console(stderr=False, force_terminal=True, width=120))
        logging.getLogger().addHandler(foreign)

        configure_logging()

        assert _rich_handlers() == [foreign], "configure_logging must not add a second handler"

        logging.getLogger("osprey.test.accepted_limitation").warning("lands-on-stdout")

        captured = capsys.readouterr()
        assert "lands-on-stdout" in captured.out
        assert "lands-on-stdout" not in captured.err
