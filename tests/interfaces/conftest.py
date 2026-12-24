"""Shared fixtures for real-browser Playwright suites under ``tests/interfaces/``.

Extracted from the byte-identical boilerplate duplicated across
``design_system/test_behavioral.py``, ``design_system/test_visual.py``, and
``web_terminal/test_panels_browser.py``: the free-port/wait-for-port helpers,
the generic FastAPI-on-a-background-thread launcher, and the function-scoped
Playwright browser fixture. Suite-specific live-server wrappers (hub launchers
with their own patch sets) stay local to each file.

The one autouse fixture here anchors the **agent-data root** in ``tmp_path``.
The web terminal's lifespan claims the deployment's control-context record, so
every suite that boots that app writes one — into the developer's or the
runner's own checkout when nothing says otherwise, which is the leak
``tests/conftest.py::no_agent_data_in_the_repo`` fails the session for. Ten
modules under this tree do it; the guard is spelled once here rather than in
each of them, so a new suite cannot reintroduce the leak by forgetting to stamp.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager, redirect_stderr
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pytest
import yaml

from osprey.interfaces._serving import authorize_browser_context, run_app_server

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Browser, Playwright

__all__ = [
    "BROWSER_ENGINES",
    "chromium_browser",
    "launch_graph_channel_finder",
    "use_process_web_credentials",
    "webkit_browser",
    "write_graph_config",
]

# ---------------------------------------------------------------------------
# Playwright availability guard
# ---------------------------------------------------------------------------

try:
    from playwright.sync_api import sync_playwright

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PLAYWRIGHT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Server-side ``requests`` auth seam
# ---------------------------------------------------------------------------
#
# The browser suites in this tree drive server-side events out of band from the
# browser — an agent MCP call, an SSE trigger — with the ``requests`` library,
# hitting the same gated interface app the page is looking at (POST
# /api/panel-visibility, /api/agent-activity, /__test__/… helpers). Those calls
# carry no browser cookie, so under WebAuthMiddleware they are refused with 401.
#
# The root-conftest auth seam (task 9.1) force-sets the operator-secret header on
# TestClient and httpx clients, but not on ``requests`` — which only these
# real-browser suites use. This mirrors that mechanism for ``requests``: it adds
# ``X-Osprey-Terminal-Secret`` (read from this process's credential holder, the
# same object the in-process server's gate verifies against) to every loopback
# request. Mutating POSTs and PATCHes pass too: the gate checks the ``Origin``
# header on every credential path, operator header included, but only when one is
# PRESENT — and neither ``requests`` nor ``TestClient`` sends an ``Origin`` on a
# programmatic call, so the check never applies to these.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _auth_seam_on() -> bool:
    """Whether the root conftest's auth seam is currently enabled.

    Read defensively so a ``@pytest.mark.no_auth_seam`` test — which flips the
    root ``_AUTH_SEAM_ON`` global to assert an *unauthenticated* refusal — is
    honored here too, and so this file does not hard-depend on that internal.
    """
    try:
        import tests.conftest as root_conftest

        return bool(getattr(root_conftest, "_AUTH_SEAM_ON", True))
    except Exception:  # pragma: no cover - the root conftest is always importable
        return True


def _process_operator_secret() -> str | None:
    """This process's operator secret, or ``None`` when it cannot be resolved.

    The in-process interface servers share this holder, so the secret it returns
    is exactly the one their gate accepts. Populating the holder here is harmless
    — the server reuses the same object — but a container-shape misconfiguration
    (a declared bind host with no secret) raises, which is mapped to ``None`` so
    the seam simply injects nothing rather than breaking request dispatch.
    """
    from osprey.interfaces.web_auth import get_web_credentials

    try:
        return get_web_credentials().operator_secret
    except RuntimeError:
        return None


def use_process_web_credentials(app: Any) -> None:
    """Re-point a **module-level singleton** app's gate at this test's credentials.

    ``configure_interface_app`` caches the process credential holder on
    ``app.state.web_credentials`` when the app is built, and
    :class:`WebAuthMiddleware` verifies against whatever is cached there. The
    root conftest's ``reset_web_credentials_between_tests`` then replaces the
    *process* holder before every test — deliberately, so population stays
    testable in isolation — but it cannot reach an app that was built before it
    ran.

    For an app created inside the test body (which is every other browser suite
    here) the cached holder and the process holder are the same object, so
    nothing has to be done. For an app imported at module scope
    (``bluesky_web.app.app``) they diverge after the first reset, and the gate
    ends up verifying against a holder nothing else in the process can see: the
    operator header the two seams above inject, and the session
    :func:`authorize_browser_context` mints, both come from the *current*
    holder and are refused as "invalid credential".

    Call this immediately before serving such an app. It assigns rather than
    calling ``get_web_credentials(app)``, which would find the stale cached
    object and return it untouched.
    """
    from osprey.interfaces.web_auth import get_web_credentials

    app.state.web_credentials = get_web_credentials()


# Both seams below restore by hand in a ``finally`` rather than taking the
# ``monkeypatch`` fixture. That was once load-bearing: an autouse fixture that
# requests ``monkeypatch`` pulls it into EVERY test's fixture closure, and
# autouse fixtures are set up first — so ``monkeypatch`` is created before the
# test's own fixtures and torn down AFTER them. That inversion breaks any
# fixture that wraps a ``mock.patch`` around a target the test body then
# re-points with ``monkeypatch.setattr``: the patch's ``__exit__`` puts the real
# object back first, and ``monkeypatch.undo()`` then restores the value it
# captured — the mock — leaving it installed for the rest of the worker.
# ``tests/interfaces/channel_finder`` was exactly that shape, and the leaked
# ``MagicMock`` answered every later config read in the worker — which is how
# an unrelated store suite ended up resolving its repo root one directory short.
#
# The suite-wide ``_isolate_ahead_of_monkeypatch`` (``tests/conftest.py``) does request
# ``monkeypatch``, so that early creation is the normal order everywhere. What
# keeps it harmless is the invariant on the other side: a fixture and a test
# body that repoint the SAME seam must both go through ``monkeypatch`` (see
# ``_patch_config`` in
# ``channel_finder/conftest.py``), so their undos stack in one list and unwind
# LIFO. Never wrap a fixture-level ``mock.patch`` around a target a test body
# monkeypatches.


@pytest.fixture(autouse=True)
def _requests_auth_seam() -> Iterator[None]:
    """Authenticate every loopback ``requests`` call the browser suites make.

    Wraps ``requests.sessions.Session.request`` (through which the module-level
    ``requests.post``/``get``/``patch`` helpers all funnel) to add the operator
    secret header for requests to a loopback host. Restored at the end of each
    test, so it never touches non-interface tests that run later in the session.
    """
    import requests

    from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER

    original_request = requests.sessions.Session.request

    def _seamed_request(self, method, url, **kwargs):
        if _auth_seam_on() and urlsplit(str(url)).hostname in _LOOPBACK_HOSTS:
            secret = _process_operator_secret()
            if secret:
                headers = dict(kwargs.get("headers") or {})
                headers.setdefault(OPERATOR_SECRET_HEADER, secret)
                kwargs["headers"] = headers
        return original_request(self, method, url, **kwargs)

    requests.sessions.Session.request = _seamed_request
    try:
        yield
    finally:
        requests.sessions.Session.request = original_request


@pytest.fixture(autouse=True)
def _httpx_auth_seam() -> Iterator[None]:
    """Authenticate every loopback **sync** ``httpx`` call these suites make.

    Sibling of :func:`_requests_auth_seam`, for the other HTTP client this tree
    reaches a live server with: ``tests/interfaces/bluesky_web`` drives its
    :func:`bluesky_live_server` fixture with the module-level ``httpx.get``
    helpers, which under the hood build a throwaway :class:`httpx.Client`.

    Neither existing seam covers that client. The root-conftest seam
    (``tests/conftest.py``) patches ``httpx.AsyncClient.__init__`` and derives the
    secret from the ASGI app attached to the client's transport — a live server
    reached over a real socket has no such app, so that mechanism cannot apply
    here even in principle. The ``requests`` seam above covers a different
    library. Hence this one: same rule as ``requests`` (loopback host only, read
    the secret from *this process's* credential holder, which is the very holder
    the in-process server's gate verifies against), applied at
    ``httpx.Client.send`` — the single funnel every sync path reaches, including
    the module-level ``httpx.get``/``post`` helpers.

    ``httpx.AsyncClient`` does **not** inherit from ``httpx.Client``, so this
    never double-injects on top of the root seam. Starlette's ``TestClient``
    *does* subclass it, but its ``base_url`` host is ``testserver`` rather than a
    loopback address, so it is filtered out here and keeps using the root seam's
    app-derived secret.
    """
    import httpx

    from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER

    original_send = httpx.Client.send

    def _seamed_send(self, request, **kwargs):
        if _auth_seam_on() and request.url.host in _LOOPBACK_HOSTS:
            secret = _process_operator_secret()
            if secret and OPERATOR_SECRET_HEADER not in request.headers:
                request.headers[OPERATOR_SECRET_HEADER] = secret
        return original_send(self, request, **kwargs)

    httpx.Client.send = _seamed_send
    try:
        yield
    finally:
        httpx.Client.send = original_send


@pytest.fixture(autouse=True)
def _agent_data_root_in_tmp(tmp_path, monkeypatch):
    """Keep the control-context record an app lifespan claims out of the checkout.

    Stamped rather than patched, because the stamp is the anchor every reader of
    that record resolves through — this process, any connector-host child it
    would spawn, and any subprocess that inherits the environment. A test that
    wants a different root sets its own: an explicitly requested fixture is set
    up after this one and re-stamps the same variable.
    """
    root = tmp_path / "agent-data-root" / "var" / "agent_data"
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    return root


# ---------------------------------------------------------------------------
# Graph-paradigm Channel Finder launcher
# ---------------------------------------------------------------------------
#
# The graph paradigm has no database file to point an app at: it is selected by
# config alone and reads a store over the network. So a lane that wants to see
# the graph UI — the load smoke, the visual baselines — needs two things this
# tree cannot supply per suite without duplicating them: a config on disk that
# resolves to ``pipeline_mode: graph``, and a store seam that answers without a
# store running. Both live here, beside ``run_app_server``, so every lane boots
# the same app over the same corpus.


def write_graph_config(tmp_path: Path | str) -> Path:
    """Write a graph-paradigm ``config.yml`` into *tmp_path* and return its path.

    The block is the one a graph render produces: a ``pipeline_mode`` of
    ``graph`` with no ``pipelines`` entry at all (there is no database to
    configure), plus the ``services.graphdb`` block that names the store. The
    URI it names is the fixture corpus's ``DEMO_STORE_URI``, so the config on
    disk and the URI the fake store reports cannot drift apart.

    The search index is built at the render-relative path a build writes it
    to, beside the config. A launched app opens the index there, so the
    alternative is an app whose search, ontology and statistics all answer "no
    index" — the shell of the graph UI rather than the graph UI.

    Args:
        tmp_path: Directory to write the config into, and to build the search
            index in.

    Returns:
        Path to the written ``config.yml``.
    """
    from osprey.deployment.graphdb_service import resolve_graph_index_path
    from tests.interfaces.channel_finder.graph_fixture import DEMO_STORE_URI, build_demo_index

    index_dir = resolve_graph_index_path(None, Path(tmp_path)).parent
    index_dir.mkdir(parents=True, exist_ok=True)
    build_demo_index(index_dir)
    config = {
        "channel_finder": {"pipeline_mode": "graph", "pipelines": None},
        "services": {"graphdb": {"uri": DEMO_STORE_URI}},
    }
    config_path = Path(tmp_path) / "config.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


@contextmanager
def launch_graph_channel_finder(
    tmp_path: Path | str,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> Iterator[str]:
    """Serve the Channel Finder in graph mode over the shared demo corpus.

    Mirrors ``launch_channel_finder`` in ``_launchers.py`` — same
    contract, same yielded live base URL — with the two differences the graph
    paradigm needs: a config that selects it, and the app's ``_make_graph_context``
    seam repointed at the fake store from
    ``tests.interfaces.channel_finder.graph_fixture``. No graph database is
    dialled, so the lane runs anywhere.

    Args:
        tmp_path: Directory to use as the project root and config location.
        monkeypatch: The test's patcher. Omit it — as a ``VisualTarget``
            server factory must, since it is handed only a path — and a
            private one is created and undone with the server.

    Yields:
        The live server's base URL, e.g. ``"http://127.0.0.1:54321"``.
    """
    from osprey.interfaces.channel_finder import app as app_module
    from tests.interfaces.channel_finder.graph_fixture import demo_context

    with ExitStack() as stack:
        if monkeypatch is None:
            monkeypatch = stack.enter_context(pytest.MonkeyPatch.context())

        config_path = write_graph_config(tmp_path)
        monkeypatch.chdir(tmp_path)
        # Named explicitly as well as reached through the working directory:
        # ``OSPREY_CONFIG`` is what every deployed process gets, and it settles
        # the resolution regardless of where the runner happens to be standing.
        monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
        monkeypatch.setattr(app_module, "_make_graph_context", demo_context)

        app = app_module.create_app(project_cwd=str(tmp_path))
        with run_app_server(app) as base_url:
            yield base_url


#: The Playwright engines this tree launches, with one ``<engine>_browser``
#: fixture each. The browser lane installs exactly these, and
#: ``tests/deployment/test_ci_workflow_wiring.py`` holds it there.
BROWSER_ENGINES: tuple[str, ...] = ("chromium", "webkit")


# ---------------------------------------------------------------------------
# Function-scoped chromium fixture
# ---------------------------------------------------------------------------
#
# Intentionally function-scoped (not session-scoped): sync_playwright() runs
# an asyncio event loop on the main thread while alive, which makes
# asyncio.Runner.run() raise "cannot be called from a running event loop" in
# any pytest-asyncio async tests that share the session.  Closing and
# restarting playwright per test (~0.5s overhead) is cheaper than the
# ordering-dependent failures that a session-scoped fixture would cause.


#: Seeded into every context this fixture hands out: the onboarding tour is
#: already dismissed. Under the default ``once`` policy the invite card opens a
#: short while after boot on the fresh profile a browser test runs under, takes
#: focus and lays a scrim over the shell — so a test still working when it
#: arrives reads a click that never lands, or focus outside the dialog it was
#: walking. The delay is what makes it a question of timing rather than a
#: constant, and the shell it covers belongs to no one suite, so the seed
#: belongs here rather than in each of them. No coverage is lost to it: the
#: invite card's own behaviour belongs to tour.test.mjs, and
#: web_terminal/test_tour.py owns policy resolution and the /api/panels echo,
#: neither of which opens a browser.
#:
#: The key is answered rather than only written. tour.js reads it through
#: ``scopedStorageKey``, so on a multi-user mount it is per render
#: (``…-v1--alice``) and the scope comes from an attribute the server stamps on
#: ``<html>`` — which an init script cannot read, because it runs before that
#: element exists. Seeding the bare key alone therefore dismisses the invite on
#: a single-user page and leaves it armed on a scoped one. Answering the key
#: and its scoped variants needs neither the scope nor an ordering, and the
#: bare key is written too so a page that enumerates storage still sees it.
#:
#: This is the only seed in the tree. A suite that also writes the bare key
#: in an init script of its own adds nothing — the wrapper above already
#: answers for it, scoped or not — and states the narrower of the two
#: behaviours next to code that needs the wider one, which is how the next
#: copy comes to be written. ``test_shared_tour_seam_contract.py`` is what
#: keeps the count at one.
#:
#: A browser test that wants the invite opts out by adding :data:`OFFER_TOUR`
#: as a page-level init script, which runs after the context's. Clearing the
#: key is not enough on its own: while the wrapper is installed it answers for
#: the key whatever storage holds. So the seed parks the real reader on
#: ``Storage.prototype.getItem.osprey_real``, and on ``osprey_seeded`` the key
#: it wrote on this load — or ``null`` when the key was already there, because
#: then the page itself wrote it on an earlier load and taking it back would
#: undo a dismissal the test is about.
_DISMISS_TOUR = """
(function () {
  var BASE = 'osprey-tour-dismissed-v2';
  var SCOPED = BASE + '--';
  var seeded = null;
  try {
    if (localStorage.getItem(BASE) === null) seeded = BASE;
    localStorage.setItem(BASE, '1');
  } catch (e) {}
  var read = Storage.prototype.getItem;
  var wrapper = function (key) {
    var name = String(key);
    var mine = name === BASE || name.indexOf(SCOPED) === 0;
    return mine ? '1' : read.call(this, key);
  };
  wrapper.osprey_real = read;
  wrapper.osprey_seeded = seeded;
  Storage.prototype.getItem = wrapper;
})();
"""

#: The opt-out: a page-level init script for the browser test whose subject is
#: the invite. It undoes :data:`_DISMISS_TOUR` on every load — the real reader
#: goes back, and the write the seed made on this load is taken back — so the
#: page starts each load with exactly the dismissal state it wrote itself.
OFFER_TOUR = """
(function () {
  var wrapper = Storage.prototype.getItem;
  if (!wrapper.osprey_real) return;
  Storage.prototype.getItem = wrapper.osprey_real;
  try {
    if (wrapper.osprey_seeded) localStorage.removeItem(wrapper.osprey_seeded);
  } catch (e) {}
})();
"""


def _install_auth_seam(browser: Browser) -> None:
    """Wrap ``browser.new_context``/``new_page`` so each is authorized on creation.

    Every interface app these suites launch (through :func:`run_app_server`)
    installs :class:`~osprey.interfaces.common_middleware.WebAuthMiddleware`,
    which refuses an unauthenticated navigation with ``401`` — so a page opened
    from a bare context never renders and every DOM assertion times out. The apps
    run in *this* process, so :func:`authorize_browser_context` can mint a
    session directly in the shared credential holder and install it as the
    session cookie; wrapping the two context/page factories here means individual
    tests keep calling ``browser.new_page()`` / ``browser.new_context()``
    unchanged and get an authorized context transparently.

    Both factories are wrapped because ``new_page`` builds its own throwaway
    context internally rather than routing through the public ``new_context``, so
    wrapping only one would leave the other path unauthenticated. The session is
    minted per call, at page/context creation time — which is inside the test
    body, after the live server (and thus this process's populated credential
    holder) exists. The Playwright sync objects carry no ``__slots__``, so the
    instance-level reassignment below is well defined.
    """
    original_new_context = browser.new_context
    original_new_page = browser.new_page

    def new_context(*args, **kwargs):
        context = original_new_context(*args, **kwargs)
        authorize_browser_context(context)
        context.add_init_script(_DISMISS_TOUR)
        return context

    def new_page(*args, **kwargs):
        page = original_new_page(*args, **kwargs)
        authorize_browser_context(page.context)
        page.context.add_init_script(_DISMISS_TOUR)
        return page

    browser.new_context = new_context
    browser.new_page = new_page


@pytest.fixture(scope="module")
def _playwright() -> Iterator[Playwright]:
    """The module's one Playwright driver; a second cannot start while it is up.

    sync_playwright().start() spins up an asyncio loop on the main thread. It
    MUST be stopped on every exit path: leaking it makes every later
    asyncio.run()/pytest-asyncio test in the session raise "Runner.run() cannot
    be called from a running event loop".
    """
    if not _PLAYWRIGHT_AVAILABLE:
        pytest.skip("playwright package not installed")
    pw = sync_playwright().start()
    try:
        yield pw
    finally:
        pw.stop()


@contextmanager
def _launched_browser(pw: Playwright, engine: str) -> Iterator[Browser]:
    """Launch one Playwright engine headless, pre-authorized against the auth gate.

    Skips if the engine's binary is absent. The yielded browser's
    ``new_context``/``new_page`` are wrapped by :func:`_install_auth_seam`.

    Args:
        pw: The running Playwright driver.
        engine: A name from :data:`BROWSER_ENGINES`.
    """
    try:
        browser = getattr(pw, engine).launch(headless=True)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"{engine} binary not available: {exc}")

    _install_auth_seam(browser)
    try:
        yield browser
    finally:
        browser.close()


#: Per process, each engine's skip reason (``None`` when it launches), probed once.
_ENGINE_SKIP_REASONS: dict[str, str | None] = {}


def _engine_skip_reason(engine: str) -> str | None:
    """Why :func:`_launched_browser` would skip for ``engine``, or ``None`` if it would not.

    The probe is the fixture's own launch, so the reason text is the one its
    skip would give. On a host without the binary the launch fails before any
    browser starts; Playwright is stopped on every path, as in the fixture.

    The probe runs at collection, outside output capture, and Playwright hands
    its Node driver ``sys.stderr``'s descriptor: the session's real stderr, a
    pipe the xdist controller writes its report to. Node switches an inherited
    pipe to non-blocking while it runs, and a controller write that meets a
    full pipe then fails with ``BlockingIOError``. The driver gets ``/dev/null``.
    """
    if engine not in _ENGINE_SKIP_REASONS:
        reason = None
        if not _PLAYWRIGHT_AVAILABLE:
            reason = "playwright package not installed"
        else:
            with open(os.devnull, "w") as sink, redirect_stderr(sink):
                pw = sync_playwright().start()
                try:
                    getattr(pw, engine).launch(headless=True).close()
                except Exception as exc:
                    reason = f"{engine} binary not available: {exc}"
                finally:
                    pw.stop()
        _ENGINE_SKIP_REASONS[engine] = reason
    return _ENGINE_SKIP_REASONS[engine]


def _requested_fixtures(item: pytest.Item) -> set[str]:
    """The fixtures ``item`` requests: its closure, plus any named by a parametrized fixture."""
    callspec = getattr(item, "callspec", None)
    params = callspec.params.values() if callspec else ()
    return set(getattr(item, "fixturenames", ())) | {p for p in params if isinstance(p, str)}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip, before any setup, every test that needs a browser engine this host lacks.

    Without this, a test whose ``<engine>_browser`` fixture is going to skip
    first builds every fixture it requests ahead of it (a deployment, a served
    hub) and starts a Playwright driver, only to throw both away. A test needs
    an engine when its fixture closure holds that engine's fixture, or when a
    parametrized fixture is handed the fixture's name to request it by. Runs
    last, so tests deselected by ``-m``/``-k`` cost no probe. The fixture's own
    skip stays as the fallback for a launch that fails only later.
    """
    here = Path(__file__).parent
    for item in items:
        if not item.path.is_relative_to(here):
            continue  # the hook sees the whole session; the fixtures live only here
        requested = _requested_fixtures(item)
        for engine in BROWSER_ENGINES:
            if f"{engine}_browser" in requested and (reason := _engine_skip_reason(engine)):
                item.add_marker(pytest.mark.skip(reason=reason))
                break


@contextmanager
def _own_contexts(browser: Browser) -> Iterator[Browser]:
    """*browser* for one test, whose contexts are closed when the test ends.

    A context holds its own cookies, storage, workers and pages, so the next
    test sees nothing of this one.
    """
    try:
        yield browser
    finally:
        for context in browser.contexts:
            context.close()


@pytest.fixture(scope="module")
def _module_chromium(_playwright: Playwright) -> Iterator[Browser]:
    with _launched_browser(_playwright, "chromium") as browser:
        yield browser


@pytest.fixture(scope="module")
def _module_webkit(_playwright: Playwright) -> Iterator[Browser]:
    with _launched_browser(_playwright, "webkit") as browser:
        yield browser


@pytest.fixture
def chromium_browser(_module_chromium: Browser) -> Iterator[Browser]:
    """The module's Playwright browser, pre-authorized against the auth gate.

    Launched once per module, never longer: Playwright's loop runs on the main
    thread while it is up, and an asyncio test cannot run beside it. Skips if
    the chromium binary is absent. The yielded browser's
    ``new_context``/``new_page`` are wrapped by :func:`_install_auth_seam` so
    every page opened from it carries a valid operator session cookie for the
    in-process interface servers these suites drive.
    """
    with _own_contexts(_module_chromium) as browser:
        yield browser


@pytest.fixture
def webkit_browser(_module_webkit: Browser) -> Iterator[Browser]:
    """The module's WebKit browser, pre-authorized against the auth gate.

    WebKit is Safari's engine; this fixture exists so code built on pointer
    gestures gets proof in that engine as well as in Chromium. Skips if the
    webkit binary is absent, and wraps ``new_context``/``new_page`` exactly as
    :func:`chromium_browser` does.
    """
    with _own_contexts(_module_webkit) as browser:
        yield browser
