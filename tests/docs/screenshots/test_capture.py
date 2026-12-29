"""Unit tests for the doc-screenshot capture runner.

CI-safe: the pure helpers (versioning, manifest I/O, filename shaping) never
touch a browser, and the one real end-to-end capture skips cleanly when the
chromium binary or Playwright is unavailable.
"""

from __future__ import annotations

import gc
import json

import pytest
from docs.screenshots import capture, recipes
from docs.screenshots.capture import (
    ScreenshotSkip,
    _output_filename,
    osprey_version,
    stamp_manifest,
)
from docs.screenshots.recipes import DocShot, SubView
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from playwright.sync_api import Error as PlaywrightError

# ---------------------------------------------------------------------------
# App factory resolvable by dotted path (importlib in _capture_standalone)
# ---------------------------------------------------------------------------

_TRIVIAL_HTML = (
    "<!doctype html><html><head><title>t</title></head><body>"
    '<div id="target" style="width:100px;height:40px;background:#333"></div>'
    "</body></html>"
)


def make_trivial_app() -> FastAPI:
    """Zero-arg FastAPI factory whose ``/`` serves a fixed-size target element."""
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        return _TRIVIAL_HTML

    return app


# ---------------------------------------------------------------------------
# Version + filename helpers
# ---------------------------------------------------------------------------


def test_osprey_version_is_the_package_version() -> None:
    import osprey

    assert osprey_version() == osprey.__version__


def test_output_filename_theme_suffix_rule() -> None:
    # Single-theme recipes carry no theme suffix (parity with e.g. ariel_search.png).
    assert _output_filename("x", "light", 1) == "x.png"
    # Multi-theme recipes disambiguate with a theme suffix.
    assert _output_filename("x", "light", 2) == "x_light.png"
    assert _output_filename("x", "dark", 2) == "x_dark.png"


def test_subview_single_theme_filename_parity() -> None:
    shot = DocShot(
        name="ariel",
        environment="standalone_interface",
        kind="static",
        app_factory="tests.docs.screenshots.test_capture:make_trivial_app",
        themes=("light",),
        subviews=(
            SubView(anchor="#search", out="ariel_search"),
            SubView(anchor="#browse", out="ariel_browse"),
        ),
    )
    names = [_output_filename(out, "light", len(shot.themes)) for out in shot.output_names()]
    assert names == ["ariel_search.png", "ariel_browse.png"]


# ---------------------------------------------------------------------------
# Manifest round-trip
# ---------------------------------------------------------------------------


def test_manifest_round_trip_and_overwrite(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)

    stamp_manifest("alpha", "static")
    stamp_manifest("beta", "agentic")

    manifest = json.loads((tmp_path / recipes.MANIFEST_NAME).read_text())
    assert set(manifest) == {"alpha", "beta"}
    for name, expected_kind in (("alpha", "static"), ("beta", "agentic")):
        entry = manifest[name]
        assert set(entry) == {"osprey_version", "captured_utc", "kind"}
        assert entry["kind"] == expected_kind
        assert entry["osprey_version"]
        assert entry["captured_utc"]

    # A second stamp of the same name overwrites in place (idempotent shape).
    stamp_manifest("alpha", "agentic")
    manifest = json.loads((tmp_path / recipes.MANIFEST_NAME).read_text())
    assert set(manifest) == {"alpha", "beta"}
    assert manifest["alpha"]["kind"] == "agentic"


def test_manifest_recovers_from_malformed_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)
    (tmp_path / recipes.MANIFEST_NAME).write_text("not json at all")

    stamp_manifest("gamma", "static")

    manifest = json.loads((tmp_path / recipes.MANIFEST_NAME).read_text())
    assert set(manifest) == {"gamma"}


# ---------------------------------------------------------------------------
# tutorial_stack seam
# ---------------------------------------------------------------------------


def test_tutorial_stack_provider_skips(monkeypatch) -> None:
    # When the container stack can't be brought up, capture_tutorial_stack must
    # degrade to a ScreenshotSkip rather than crash. Hermetic: mock the stack
    # builder to skip so this never touches a real container runtime (keeping
    # this file CI-safe regardless of whether podman happens to be running).
    from contextlib import contextmanager

    @contextmanager
    def _skip_stack(sets=()):  # noqa: ARG001
        raise ScreenshotSkip("container runtime unavailable")
        yield  # pragma: no cover - unreachable; marks this a generator

    monkeypatch.setattr(capture, "tutorial_stack", _skip_stack)

    shot = DocShot(
        name="hero",
        environment="tutorial_stack",
        kind="static",
    )
    with pytest.raises(ScreenshotSkip):
        capture.capture_tutorial_stack(lambda: None, shot, agentic=False)


# ---------------------------------------------------------------------------
# Playwright driver start (a driver that cannot start is a named skip)
# ---------------------------------------------------------------------------


class _DriverThatWillNotStart:
    """Stands in for ``sync_playwright()`` whose ``start()`` raises ``error``."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def start(self):
        raise self.error


@pytest.mark.parametrize(
    "node_options",
    [None, "--require /gone/preload.js"],
    ids=["no-node-options", "node-options"],
)
def test_driver_that_exits_before_its_handshake_is_a_skip(monkeypatch, node_options) -> None:
    error = Exception("Connection closed while reading from the driver")
    stub = _DriverThatWillNotStart(error)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: stub)
    if node_options is None:
        monkeypatch.delenv("NODE_OPTIONS", raising=False)
    else:
        monkeypatch.setenv("NODE_OPTIONS", node_options)

    with pytest.raises(ScreenshotSkip, match="exited before its handshake") as info:
        with capture.chromium_context():
            pytest.fail("no browser should be yielded")

    assert info.value.__cause__ is error
    if node_options is None:
        assert "NODE_OPTIONS" not in str(info.value)
    else:
        assert "NODE_OPTIONS='--require /gone/preload.js'" in str(info.value)


def test_driver_that_cannot_be_spawned_is_a_skip(monkeypatch) -> None:
    error = FileNotFoundError(2, "No such file or directory", "/gone/node")
    stub = _DriverThatWillNotStart(error)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: stub)
    monkeypatch.setenv("NODE_OPTIONS", "--require /gone/preload.js")

    with pytest.raises(ScreenshotSkip, match="playwright driver did not start") as info:
        with capture.chromium_context():
            pytest.fail("no browser should be yielded")

    assert "/gone/node" in str(info.value)
    assert "NODE_OPTIONS" not in str(info.value)
    assert info.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        AttributeError("boom"),
        PlaywrightError("It looks like you are using Playwright Sync API inside the asyncio loop."),
        RuntimeError("boom"),
    ],
    ids=["attribute-error", "sync-api-in-loop", "runtime-error"],
)
def test_other_start_failures_are_not_a_skip(monkeypatch, error) -> None:
    stub = _DriverThatWillNotStart(error)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: stub)

    with pytest.raises(type(error)) as info:
        with capture.chromium_context():
            pytest.fail("no browser should be yielded")

    assert info.value is error


def test_a_real_driver_killed_by_its_preload_is_a_skip(monkeypatch, tmp_path) -> None:
    # The preload file is never created, so node exits before the driver handshake.
    monkeypatch.setenv("NODE_OPTIONS", f"--require {tmp_path / 'deleted-preload.js'}")

    with pytest.raises(ScreenshotSkip, match="exited before its handshake"):
        with capture.chromium_context():
            pytest.fail("no browser should be yielded")


@pytest.mark.usefixtures("earlier_garbage_frozen")
def test_a_real_driver_killed_by_its_preload_leaves_no_task_error_behind(
    monkeypatch, tmp_path, caplog
) -> None:
    # The dead driver's handshake failure is the skip's cause. If nothing reads it, asyncio
    # reports it whenever the garbage collector reaches it -- in whichever later test, and
    # into whichever stream that test is capturing.
    monkeypatch.setenv("NODE_OPTIONS", f"--require {tmp_path / 'deleted-preload.js'}")

    with pytest.raises(ScreenshotSkip, match="exited before its handshake"):
        with capture.chromium_context():
            pytest.fail("no browser should be yielded")
    gc.collect()

    assert [r.getMessage() for r in caplog.records if r.name == "asyncio"] == []


# ---------------------------------------------------------------------------
# hermetic_hub recipes go through the contact sheet's capture routine
# ---------------------------------------------------------------------------


def test_hermetic_hub_recipe_captures_each_theme_in_its_mode(tmp_path, monkeypatch) -> None:
    from contextlib import contextmanager

    from docs.screenshots import contact_sheet

    hub = object()
    calls: list[tuple] = []

    @contextmanager
    def _stub_hub():
        yield hub

    def _record(_browser, got_hub, theme, mode, dest, *, stage=None, element=None, **_kw):
        assert got_hub is hub
        assert element == "#crop"
        calls.append((theme, mode, stage, dest))

    monkeypatch.setattr(contact_sheet, "hermetic_hub", _stub_hub)
    monkeypatch.setattr(contact_sheet, "capture_hub_view", _record)
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)

    recipe = DocShot(
        name="hub_probe",
        environment="hermetic_hub",
        kind="static",
        stage="probe",
        capture_mode="element",
        element_selector="#crop",
        themes=("light", "dark"),
    )
    paths = capture._capture_hermetic_hub(object(), recipe)

    by_theme = {theme: (mode, stage, dest) for theme, mode, stage, dest in calls}
    assert len(calls) == len(recipe.themes) == 2
    assert by_theme["light"] == ("chat", "probe", tmp_path / "hub_probe_light.png")
    assert by_theme["dark"] == ("chat", "probe", tmp_path / "hub_probe_dark.png")
    assert sorted(paths) == sorted(dest for *_, dest in calls)


# ---------------------------------------------------------------------------
# Real standalone element-crop capture (skips cleanly without chromium)
# ---------------------------------------------------------------------------


def test_standalone_element_capture_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)

    shot = DocShot(
        name="trivial",
        environment="standalone_interface",
        kind="static",
        app_factory="tests.docs.screenshots.test_capture:make_trivial_app",
        capture_mode="element",
        element_selector="#target",
        themes=("light",),
    )

    try:
        with capture.chromium_context() as browser:
            paths = capture._capture_standalone(browser, shot)
    except ScreenshotSkip as exc:
        pytest.skip(f"chromium/playwright unavailable: {exc}")

    assert len(paths) == 1
    png_path = paths[0]
    assert png_path == tmp_path / "trivial.png"
    assert png_path.exists()
    data = png_path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 8


# --- artifact server requests ---------------------------------------------------


class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_artifact_list_carries_the_operator_secret(monkeypatch) -> None:
    # The artifact server sits behind the same gate as the web terminal.
    seen = []

    def urlopen(request, **_kwargs):
        seen.append(request)
        return _Response(json.dumps({"artifacts": [{"id": "a1"}]}).encode())

    monkeypatch.setattr(capture.urllib.request, "urlopen", urlopen)
    assert capture.artifact_ids(4242, "s3cret") == {"a1"}
    (request,) = seen
    assert request.full_url == "http://127.0.0.1:4242/api/artifacts"
    assert request.get_header("X-osprey-terminal-secret") == "s3cret"


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_artifact_request_fails_loudly(monkeypatch, status) -> None:
    # An empty list would read as "no plot yet" and burn the whole budget.
    def urlopen(request, **_kwargs):
        raise capture.urllib.error.HTTPError(request.full_url, status, "no", {}, None)

    monkeypatch.setattr(capture.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        capture.fetch_artifacts(4242, "wrong")


def test_an_unreachable_artifact_server_is_an_empty_list(monkeypatch) -> None:
    def urlopen(_request, **_kwargs):
        raise capture.urllib.error.URLError("refused")

    monkeypatch.setattr(capture.urllib.request, "urlopen", urlopen)
    assert capture.fetch_artifacts(4242, "s3cret") == []


# ---------------------------------------------------------------------------
# Error-state rejection: a page in an error state never becomes a doc image
# ---------------------------------------------------------------------------


class _FakeErrorFrame:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def locator(self, _selector: str) -> _FakeErrorFrame:
        return self

    def inner_text(self, timeout: int = 0) -> str:  # noqa: ARG002
        if self.text is None:
            raise RuntimeError("frame detached")
        return self.text


class _FakeErrorElement:
    def __init__(self, visible: bool) -> None:
        self.first = self
        self.visible = visible

    def is_visible(self) -> bool:
        return self.visible


class _FakeErrorPage:
    def __init__(self, texts: list[str | None], visible: tuple[str, ...] = ()) -> None:
        self.frames = [_FakeErrorFrame(t) for t in texts]
        self.visible = visible

    def locator(self, selector: str) -> _FakeErrorElement:
        return _FakeErrorElement(selector in self.visible)


@pytest.mark.parametrize(
    ("texts", "visible", "expected"),
    [
        (["Browse Entries", "Failed to Load Entries"], (), "'Failed to Load'"),
        (["Database unavailable — search, browse"], (), "'Database unavailable'"),
        (["Agent"], (".op-error-block",), ".op-error-block"),
        (["Writes"], (".ctc-banner",), ".ctc-banner"),
    ],
)
def test_error_states_are_found(texts, visible, expected) -> None:
    problem = capture.find_error_state(_FakeErrorPage(texts, visible))
    assert problem is not None and expected in problem


def test_a_clean_page_and_a_detached_frame_pass() -> None:
    assert capture.find_error_state(_FakeErrorPage(["Search the Logbook", None])) is None


def test_reject_error_state_raises_capture_rejected() -> None:
    with pytest.raises(capture.CaptureRejected, match="ariel_browse.*Failed to Load"):
        capture.reject_error_state(_FakeErrorPage(["Failed to Load Entries"]), "ariel_browse")


def test_run_fails_a_rejected_recipe_and_keeps_going(monkeypatch, tmp_path) -> None:
    """A rejected recipe writes no manifest entry, the others still run, run() is False."""
    from contextlib import contextmanager

    stamped: list[str] = []

    @contextmanager
    def _browser():
        yield object()

    def _standalone(_browser, shot):
        if shot.name == "bad":
            raise capture.CaptureRejected("bad: the page shows 'Failed to Load'")
        return [tmp_path / f"{shot.name}.png"]

    monkeypatch.setattr(capture, "chromium_context", _browser)
    monkeypatch.setattr(capture, "_capture_standalone", _standalone)
    monkeypatch.setattr(capture, "stamp_manifest", lambda name, kind: stamped.append(name))
    shots = [
        DocShot(name=n, environment="standalone_interface", kind="static", app_factory="m:f")
        for n in ("bad", "good")
    ]
    assert capture.run(shots) is False
    assert stamped == ["good"]


# ---------------------------------------------------------------------------
# Driver sub-views: a view reached by steps, not by a URL or one click
# ---------------------------------------------------------------------------

_STEPPED_HTML = (
    "<!doctype html><html><head><title>t</title></head><body>"
    '<button id="first" onclick="document.body.dataset.step = \'1\'">first</button>'
    '<button id="second" onclick="if (document.body.dataset.step === \'1\') {'
    " const t = document.createElement('div'); t.id = 'target';"
    " t.style.cssText = 'width:100px;height:40px;background:#333';"
    ' document.body.append(t); }">second</button>'
    "</body></html>"
)


def make_stepped_app() -> FastAPI:
    """A page whose ``#target`` exists only after two clicks, in order."""
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        return _STEPPED_HTML

    return app


DRIVEN: list[str] = []


def reveal_target(page) -> None:
    """Drive :func:`make_stepped_app`'s page to its ``#target``, in two steps."""
    DRIVEN.append(page.url)
    page.click("#first")
    page.click("#second")
    page.wait_for_selector("#target")


def _driven(**subview) -> DocShot:
    return DocShot(
        name="stepped",
        environment="standalone_interface",
        kind="static",
        app_factory="tests.docs.screenshots.test_capture:make_stepped_app",
        subviews=(SubView(**{"anchor": "", "out": "stepped_view", **subview}),),
        capture_mode="element",
        element_selector="#target",
        themes=("light", "dark"),
    )


def test_a_driver_view_has_no_hash_and_no_click() -> None:
    (view,) = capture._views(_driven(driver="tests.docs.screenshots.test_capture:reveal_target"))

    assert (view.hash, view.click_selector) == ("", None)
    assert view.driver == "tests.docs.screenshots.test_capture:reveal_target"
    assert view.out == "stepped_view"


def test_a_driver_view_is_captured_in_every_theme_once_driven(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)
    DRIVEN.clear()
    shot = _driven(driver="tests.docs.screenshots.test_capture:reveal_target")

    try:
        with capture.chromium_context() as browser:
            paths = capture._capture_standalone(browser, shot)
    except ScreenshotSkip as exc:
        pytest.skip(f"chromium/playwright unavailable: {exc}")

    assert paths == [tmp_path / "stepped_view_light.png", tmp_path / "stepped_view_dark.png"]
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paths)
    assert [url.split("?")[1] for url in DRIVEN] == ["theme=light", "theme=dark"]


def make_panel_host_app() -> FastAPI:
    """A web terminal's page with one panel, whose ``#target`` two clicks reveal."""
    app = FastAPI()

    @app.get("/panel", response_class=HTMLResponse)
    async def panel() -> str:
        return _STEPPED_HTML

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        return (
            "<!doctype html><html><body><p>chat</p>"
            '<iframe class="panel-iframe" data-panel-id="demo" src="/panel"></iframe>'
            "</body></html>"
        )

    return app


def reveal_panel_target(page) -> None:
    """Drive the panel of :func:`make_panel_host_app` to its ``#target``."""
    frame = page.frame_locator('iframe[data-panel-id="demo"]')
    frame.locator("#first").click()
    frame.locator("#second").click()


def test_a_panel_recipe_runs_its_driver_and_crops_inside_the_panel(tmp_path, monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from osprey.interfaces._serving import run_app_server

    @contextmanager
    def _web(_project_dir):
        with run_app_server(make_panel_host_app()) as base_url:
            yield SimpleNamespace(base_url=base_url, operator_secret="s")

    monkeypatch.setattr(capture, "web_terminal", _web)
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)
    shot = DocShot(
        name="panel_probe",
        environment="tutorial_stack",
        kind="static",
        panel="demo",
        subviews=(
            SubView(
                anchor="",
                out="panel_view",
                driver="tests.docs.screenshots.test_capture:reveal_panel_target",
            ),
        ),
        capture_mode="element",
        element_selector="#target",
        themes=("light",),
    )

    try:
        with capture.chromium_context() as browser:
            paths = capture._capture_web_terminal_panel(browser, tmp_path, shot)
    except ScreenshotSkip as exc:
        pytest.skip(f"chromium/playwright unavailable: {exc}")

    assert paths == [tmp_path / "panel_view.png"]
    # The 100 x 40 element at two device pixels per CSS pixel, not the viewport.
    assert capture._png_dimensions(paths[0].read_bytes()) == (200, 80)


def test_validate_registry_accepts_a_resolvable_driver() -> None:
    recipes.validate_registry([_driven(driver="tests.docs.screenshots.test_capture:reveal_target")])


@pytest.mark.parametrize(
    ("subview", "match"),
    [
        ({}, "names no anchor or driver"),
        (
            {"driver": "tests.docs.screenshots.test_capture.reveal_target"},
            "is not 'module:callable'",
        ),
        ({"driver": "tests.docs.screenshots.test_capture:no_such_driver"}, "does not resolve"),
        ({"driver": "tests.docs.screenshots.no_such_module:reveal_target"}, "does not resolve"),
        ({"driver": "tests.docs.screenshots.test_capture:DRIVEN"}, "is not callable"),
    ],
)
def test_validate_registry_refuses_a_driverless_or_broken_view(subview, match) -> None:
    with pytest.raises(ValueError, match=match):
        recipes.validate_registry([_driven(**subview)])
