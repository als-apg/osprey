"""Recording on a personal Claude login: the file is placed, used and removed, never shown.

No real login is involved: every file here is a dummy made by the test.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest
from docs.screenshots import __main__ as cli
from docs.screenshots import capture

from osprey.agent_runner.provider_env import personal_login_allowed, personal_login_present
from tests.docs.screenshots.test_tutorial_stack import _cmd_of, _drive_stack, _ok_result
from tests.docs.screenshots.test_video_take import _stub_web_launch

CONTENT = b"dummy login \xff\x00 bytes"


@pytest.fixture
def login(monkeypatch, tmp_path) -> Path:
    """A dummy login file the recorder is pointed at."""
    path = tmp_path / "dummy-login.json"
    path.write_bytes(CONTENT)
    path.chmod(0o644)
    monkeypatch.setenv(capture.LOGIN_ENV, str(path))
    monkeypatch.delenv(capture.PROVIDER_ENV, raising=False)
    return path


def _init(run: Mock) -> list[str]:
    return next(_cmd_of(c) for c in run.call_args_list if "init" in _cmd_of(c))


@pytest.mark.usefixtures("login")
def test_the_deployment_allows_the_login_on_the_provider_it_reaches(monkeypatch, tmp_path) -> None:
    run = Mock(return_value=_ok_result())
    _drive_stack(monkeypatch, tmp_path, run=run)

    with capture.tutorial_stack(sets=("some.key=1",)):
        pass

    init = _init(run)
    for pair in ("provider=anthropic", "config.claude_code.allow_personal_login=true"):
        assert init[init.index(pair) - 1] == "--set"
        assert init.index(pair) < init.index("some.key=1")
    assert personal_login_allowed({"claude_code": {"allow_personal_login": True}})


def test_without_the_variable_the_deployment_allows_no_login(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(capture.LOGIN_ENV, raising=False)
    run = Mock(return_value=_ok_result())
    _drive_stack(monkeypatch, tmp_path, run=run)

    with capture.tutorial_stack():
        pass

    assert not any("allow_personal_login" in token for token in _init(run))


def test_the_login_is_in_place_before_the_terminal_starts_and_gone_after(
    monkeypatch, tmp_path, login, capfd
) -> None:
    popen, _ = _stub_web_launch(monkeypatch)
    launched = popen.return_value
    seen: dict = {}

    def launch(*_args, env, **_kwargs):
        copy = Path(env["CLAUDE_CONFIG_DIR"]) / ".credentials.json"
        seen.update(
            content=copy.read_bytes(),
            mode=stat.S_IMODE(copy.stat().st_mode),
            present=personal_login_present(env),
        )
        return launched

    popen.side_effect = launch
    with capture.web_terminal(tmp_path) as web:
        config_dir = web.claude_config_dir

    assert seen == {"content": CONTENT, "mode": 0o600, "present": True}
    assert not config_dir.exists()
    assert login.read_bytes() == CONTENT, "the named file is left as it was"
    out, err = capfd.readouterr()
    assert "dummy login" not in out + err


@pytest.mark.usefixtures("login")
def test_the_login_is_removed_when_the_terminal_never_starts(monkeypatch, tmp_path) -> None:
    popen, _ = _stub_web_launch(monkeypatch)
    made: list[Path] = []
    popen.side_effect = lambda *_a, env, **_k: (
        made.append(Path(env["CLAUDE_CONFIG_DIR"]))
        or (_ for _ in ()).throw(FileNotFoundError("osprey"))
    )

    with pytest.raises(capture.ScreenshotSkip), capture.web_terminal(tmp_path):
        pytest.fail("body must not run")

    assert made and not made[0].exists()


@pytest.mark.usefixtures("login")
def test_the_kept_session_record_holds_no_login(monkeypatch, tmp_path) -> None:
    _stub_web_launch(monkeypatch)
    keep = tmp_path / "keep"
    monkeypatch.setenv(capture.KEEP_ENV, str(keep))

    with capture.web_terminal(tmp_path) as web:
        (web.claude_config_dir / "projects").mkdir(exist_ok=True)

    assert list(keep.rglob("projects"))
    assert not list(keep.rglob(".credentials.json"))


def test_a_missing_file_skips_with_one_line_before_anything_is_built(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv(capture.LOGIN_ENV, str(tmp_path / "nope.json"))
    run = Mock(return_value=_ok_result())
    _drive_stack(monkeypatch, tmp_path, run=run)
    browser = Mock(side_effect=AssertionError("the browser started before the check"))
    monkeypatch.setattr(capture, "chromium_context", browser)

    assert cli.main(["video", "--video", "canopy", "--theme", "light"]) == 0

    lines = capsys.readouterr().err.splitlines()
    assert lines == [
        f"skipped video: OSPREY_DOCSHOTS_LOGIN_FILE names no file: {tmp_path / 'nope.json'}"
    ]
    run.assert_not_called()


def test_a_missing_browser_skips_with_one_line(monkeypatch) -> None:
    import playwright.sync_api

    driver = Mock()
    driver.chromium.launch.side_effect = RuntimeError(
        "Executable doesn't exist at /x\n\u2554\u2550\u2550\u2557\n\u2551 playwright install \u2551"
    )
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", lambda: Mock(start=lambda: driver))

    with pytest.raises(capture.ScreenshotSkip) as skipped, capture.chromium_context():
        pytest.fail("body must not run")

    assert str(skipped.value) == ("chromium binary not available: Executable doesn't exist at /x")
    driver.stop.assert_called_once_with()


@pytest.mark.usefixtures("login")
def test_a_login_and_a_provider_together_are_refused(monkeypatch) -> None:
    monkeypatch.setenv(capture.PROVIDER_ENV, "some-proxy")
    with pytest.raises(capture.ScreenshotSkip, match="both set"):
        capture.personal_login_file()


def _transcript(config_dir: Path, *models: str) -> None:
    folder = config_dir / "projects" / "p"
    folder.mkdir(parents=True)
    lines = [json.dumps({"type": "assistant", "message": {"model": m}}) for m in models]
    (folder / "s.jsonl").write_text("\n".join(["not json", '{"type": "user"}', *lines]))


@pytest.mark.usefixtures("login")
@pytest.mark.parametrize(
    ("models", "warns"),
    [(("claude-opus-x", "<synthetic>"), False), (("claude-opus-x", "claude-sonnet-x"), True)],
)
def test_the_models_that_answered_are_named(tmp_path, capsys, models, warns) -> None:
    _transcript(tmp_path, *models)

    cli._report_login_models(tmp_path)

    out = capsys.readouterr().out
    assert "claude-opus-x" in out and "synthetic" not in out
    assert ("WARNING" in out) is warns


def test_a_take_on_a_provider_key_reports_no_models(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.delenv(capture.LOGIN_ENV, raising=False)
    _transcript(tmp_path, "claude-sonnet-x")
    cli._report_login_models(tmp_path)
    assert capsys.readouterr().out == ""
