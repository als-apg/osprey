"""Tests for THE prefix contract (Task 2.1).

Multi-user deployments run one Web Terminal container per user behind a
shared nginx front door, each mounted at ``/u/<user>/``. ``compute_url_prefix()``
computes that per-container constant from ``OSPREY_TERMINAL_USER``, and every
served HTML document (``index.html``, ``session.html``) must
carry it as ``window.__OSPREY_PREFIX__`` plus an import map retargeting
root-absolute ``/design-system/`` and ``/static/`` ES-module specifiers under
it -- *before* any module script runs. FastAPI's ``root_path`` is deliberately
left EMPTY: nginx strips the ``/u/<user>`` prefix before proxying, so the app
serves bare paths, and a non-empty ``root_path`` would 404 every StaticFiles
Mount (all CSS/JS/fonts) — see ``create_app()`` and the bare-path regression
test below.

Import maps only retarget module *specifiers* resolved inside already-loaded
module code -- they do NOT touch ``<link href>``, a classic ``<script src>``,
or a module entrypoint's own ``src`` attribute (those are ordinary browser
URL resolutions). So each page's ``<head>`` assets and module-entrypoint
``src`` must also be explicitly prefixed via the ``prefixed()`` Jinja global,
which this file also covers.

Downstream tasks (2.2/2.3/3.x/4.x) all consume this exact contract, so the
shape asserted here is load-bearing.
"""

from __future__ import annotations

import re
import string
import uuid
from unittest.mock import patch

import pytest
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect

from osprey.deployment.web_terminals.roster import USERNAME_CHARSET_RE
from osprey.interfaces.common_middleware import MOUNT_SEGMENT_RE
from osprey.interfaces.web_terminal.app import compute_url_prefix, create_app
from tests.interfaces._hub import single_user_config
from tests.interfaces.web_terminal._fakes import FakePtySession
from tests.interfaces.web_terminal._started_app import terminal_client
from tests.interfaces.web_terminal._ws import recv_json

# (page id, request path) -- both served HTML documents in scope.
_PAGES = [
    ("index", "/"),
    ("session", "/static/session.html"),
]

# page id -> its module-entrypoint <script type="module" src="..."> path, or
# None if the page has no such entrypoint.
_MODULE_ENTRYPOINTS = {
    "index": "/static/js/app.js",
    "session": "/static/js/session.js",
}


@pytest.fixture
def workspace_dir(tmp_path):
    """Create a temporary workspace directory for the app to watch."""
    ws = tmp_path / "_agent_data"
    ws.mkdir()
    (ws / "README.md").write_text("# Test workspace\n")
    return ws


class TestComputeUrlPrefix:
    """Unit-level coverage of the shared prefix helper."""

    def test_empty_when_unset(self):
        # The area conftest unsets OSPREY_TERMINAL_USER for every test.
        assert compute_url_prefix() == ""

    def test_empty_when_blank(self):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "   "}):
            assert compute_url_prefix() == ""


class TestAnExplicitPrefix:
    """``OSPREY_TERMINAL_URL_PREFIX`` states the whole mount for another front door.

    JupyterHub's ``jupyter-server-proxy`` serves this app at
    ``<JUPYTERHUB_SERVICE_PREFIX>proxy/<port>/`` and strips that before it
    proxies, as nginx strips ``/u/<user>``; the fixed ``/u/<user>`` shape cannot
    spell it.
    """

    @pytest.mark.parametrize(
        ("value", "prefix"),
        [
            ("/jupyter/user/alice/proxy/8087", "/jupyter/user/alice/proxy/8087"),
            # JUPYTERHUB_SERVICE_PREFIX ends in a slash, and may be pasted in as is.
            ("/jupyter/user/alice/proxy/8087/", "/jupyter/user/alice/proxy/8087"),
            (" /user/a.b-c_d/osprey// ", "/user/a.b-c_d/osprey"),
            ("/osprey", "/osprey"),
        ],
    )
    def test_the_value_is_the_prefix_without_its_trailing_slash(self, value, prefix):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_URL_PREFIX": value}):
            assert compute_url_prefix() == prefix

    @pytest.mark.parametrize("value", ["", "   ", "/", "///"])
    def test_blank_or_the_root_is_no_prefix(self, value):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_URL_PREFIX": value}):
            assert compute_url_prefix() == ""

    def test_it_wins_over_the_terminal_user(self):
        env = {
            "OSPREY_TERMINAL_USER": "alice",
            "OSPREY_TERMINAL_URL_PREFIX": "/jupyter/user/alice/proxy/8087",
        }
        with patch.dict("os.environ", env):
            assert compute_url_prefix() == "/jupyter/user/alice/proxy/8087"

    def test_unset_leaves_the_terminal_user_prefix(self):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "alice"}):
            assert compute_url_prefix() == "/u/alice"

    #: Values a prefix cannot carry, one per way of failing.
    REFUSED = [
        "jupyter/user/alice",  # not root-absolute
        "//evil.example/x",  # protocol-relative
        "/jupyter//user",  # empty segment
        "/jupyter/../x",  # dot-segment
        "/jupyter/./x",
        "/jupyter/user/al%69ce",  # percent-encoded
        "/jupyter/user/renée",  # non-ASCII
        "/jupyter/user/a b",
        "/jupyter/user/a\r\nX-Injected: 1",  # header splitting
        "/jupyter?x=1",
        "/jupyter#frag",
        "https://hub.example.org/jupyter",
    ]

    @pytest.mark.parametrize("value", REFUSED)
    def test_a_value_no_header_or_path_can_carry_is_refused(self, value):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_URL_PREFIX": value}):
            with pytest.raises(ValueError) as refusal:
                compute_url_prefix()

        message = str(refusal.value)
        assert "OSPREY_TERMINAL_URL_PREFIX" in message
        assert repr(value.strip()) in message

    def test_a_refused_value_wins_over_a_good_user(self):
        """Never a silent fall-back to ``/u/<user>``: the operator asked for another mount."""
        env = {"OSPREY_TERMINAL_USER": "alice", "OSPREY_TERMINAL_URL_PREFIX": "/a/../b"}
        with patch.dict("os.environ", env), pytest.raises(ValueError):
            compute_url_prefix()


class TestAMountMustBeSpellable:
    """A name the prefix cannot carry is refused, not spelled.

    The prefix is put into URL paths and into header values — the
    forwarded-prefix every proxied panel request carries, the token exchange's
    ``Location`` — with no escaping on either side, and nginx matches the
    container's mount against the literal name. A name outside that class
    therefore has no front door to arrive through and fails the panel hop on
    the way out, so it is refused where it is read: the container does not
    start, and the message names the variable that has to change.

    A dot-segment is refused for a second reason: ``/u/..`` is spelled from
    characters a path may carry, and still climbs out of the mount it claims to
    name wherever something resolves it.
    """

    #: Names outside the class, one per way of leaving it.
    REFUSED = [
        "renée",
        "bob/../x",
        "alice bob",
        "al%69ce",
        "alice\nbob",
        ".",
        "..",
        "-x",
    ]

    @pytest.mark.parametrize("name", REFUSED)
    def test_a_name_no_front_door_can_route_is_refused(self, name):
        with patch.dict("os.environ", {"OSPREY_TERMINAL_USER": f" {name} "}):
            with pytest.raises(ValueError) as refusal:
                compute_url_prefix()

        message = str(refusal.value)
        assert "OSPREY_TERMINAL_USER" in message
        assert repr(name) in message

    @pytest.mark.parametrize("name", ["alice", "web-1", "a_b", "ALICE", "v1.2"])
    def test_every_name_the_roster_can_carry_is_spelled(self, name):
        """The render gate's charset is narrower, so what it admits clears this.

        Pinned by construction rather than by importing that pattern: the two
        gates answer different questions (which names a deployment can keep
        apart, which names this process can spell), and a row that admits more
        than the roster does is the one that keeps this one from tightening
        into a second roster rule.
        """
        with patch.dict("os.environ", {"OSPREY_TERMINAL_USER": name}):
            assert compute_url_prefix() == f"/u/{name}"

    def test_no_name_the_render_gate_admits_is_refused_here(self):
        """Containment, character by character, so the two cannot cross.

        The render gate is the narrower of the pair and produces every value
        this one reads in a deployed container. Loosening it by one character
        that a mount cannot spell would turn a rendered roster into a container
        that refuses to start, and the roster is written long before anyone
        finds that out.
        """
        alphabet = string.printable + "éü中"

        for char in alphabet:
            for name in (char, f"a{char}", f"a{char}b"):
                if USERNAME_CHARSET_RE.fullmatch(name):
                    assert MOUNT_SEGMENT_RE.fullmatch(name), name

    def test_a_container_named_outside_the_class_never_serves(self, workspace_dir):
        """The refusal lands at construction, before anything is served.

        ``create_app`` computes the mount once, so a misconfigured name costs
        the container its start — an operator reads one message in the logs
        instead of one 500 per panel, none of which names the variable.
        """
        with (
            patch(
                "osprey.interfaces.web_terminal.app._load_web_config",
                return_value={"watch_dir": str(workspace_dir)},
            ),
            patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "renée"}),
            pytest.raises(ValueError, match="OSPREY_TERMINAL_USER"),
        ):
            create_app(shell_command=["echo"])


def _versioned(client, mount: str) -> str:
    """*mount* as a page names it: under the app's asset fingerprint."""
    return f"{mount}/_v/{client.app.state.assets.version()}"


def _first_sheet(client, page_id: str) -> str:
    """The first style sheet *page_id* links: the shell's bundle, or the tokens."""
    if page_id == "index":
        return client.app.state.assets.bundle_url("base")
    return f"{_versioned(client, '/design-system')}/css/tokens.css"


class TestPrefixInjection:
    """``OSPREY_TERMINAL_USER=alice`` -> baked ``/u/alice`` prefix everywhere."""

    # ``_PAGES`` is shared with the tests that resolve a page's entrypoint by id; this
    # one asserts on the prefix every page carries, so the id column is not read here.
    @pytest.mark.parametrize("page_id,path", _PAGES, ids=[p[0] for p in _PAGES])
    def test_alice_prefix_baked_into_every_page(self, workspace_dir, page_id, path):  # noqa: ARG002
        with terminal_client(
            workspace_dir,
            patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "alice"}),
        ) as c:
            resp = c.get(path)
            assert resp.status_code == 200
            body = resp.text

            prefix_idx = body.index('window.__OSPREY_PREFIX__ = "/u/alice";')
            importmap_idx = body.index('type="importmap"')
            # Each root resolves under the prefix and the asset fingerprint,
            # and the fingerprinted root maps to itself so a relative import
            # from a fingerprinted module is not retargeted a second time.
            for mount in ("/design-system", "/static"):
                target = f"/u/alice{_versioned(c, mount)}/"
                assert f'"{mount}/": "{target}"' in body
                assert f'"/u/alice{mount}/": "{target}"' in body
                assert f'"{target}": "{target}"' in body

            # The prefix global must be set before any module script loads.
            first_module_idx = body.find('type="module"')
            if first_module_idx != -1:
                assert prefix_idx < first_module_idx
                assert importmap_idx < first_module_idx

            # Relative URLs resolve against the page, never a <base>.
            assert "<base" not in body.lower()

            # root_path must stay empty even with a prefix configured: see
            # test_static_mount_served_on_bare_path_when_prefix_set below.
            assert c.app.root_path == ""

    @pytest.mark.parametrize("page_id,path", _PAGES, ids=[p[0] for p in _PAGES])
    def test_an_explicit_prefix_is_baked_into_every_page(self, workspace_dir, page_id, path):
        """The JupyterHub mount reaches the page exactly as ``/u/<user>`` does."""
        hub = "/jupyter/user/alice/proxy/8087"
        with terminal_client(
            workspace_dir,
            patch.dict("os.environ", {"OSPREY_TERMINAL_URL_PREFIX": f"{hub}/"}),
        ) as c:
            body = c.get(path).text

            assert f'window.__OSPREY_PREFIX__ = "{hub}";' in body
            for mount in ("/design-system", "/static"):
                assert f'"{mount}/": "{hub}{_versioned(c, mount)}/"' in body
            design = _versioned(c, "/design-system")
            assert f'src="{hub}{design}/js/theme-boot.js"' in body
            assert f'href="{hub}{_first_sheet(c, page_id)}"' in body
            entrypoint = _MODULE_ENTRYPOINTS[page_id]
            versioned = entrypoint.replace("/static", _versioned(c, "/static"), 1)
            assert f'src="{hub}{versioned}"' in body
            assert c.app.root_path == ""
            # The bare paths the proxy forwards still serve.
            assert c.get("/static/js/app.js").status_code == 200

    def test_static_mount_served_on_bare_path_when_prefix_set(self, workspace_dir):
        """Regression: with a prefix configured, real StaticFiles-mounted
        assets must still serve on their BARE path.

        nginx strips ``/u/<user>`` before proxying (nginx.conf.j2), so the app
        only ever receives bare ``/static/…`` / ``/design-system/…`` paths. A
        non-empty ``FastAPI(root_path=…)`` used to make Starlette's Mount
        routing expect the prefix in the path and 404 every asset — loading the
        multi-user UI with no CSS/JS/fonts. The last request pins the other
        half: the prefixed form is no route.
        """
        with terminal_client(
            workspace_dir, patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "alice"})
        ) as c:
            assert c.app.root_path == ""  # never the prefix — see create_app note
            # The bare paths nginx actually forwards must serve the assets.
            assert c.get("/static/js/app.js").status_code == 200
            assert c.get("/design-system/js/theme-boot.js").status_code == 200
            # The literal prefixed form is never tolerated: nginx does not send
            # it, and a route that answered it would mask the bare-path fix.
            assert c.get("/u/alice/static/js/app.js").status_code == 404


class TestHeadAssetAndEntrypointPrefixing:
    """``<link href>``/classic ``<script src>``/module-entrypoint ``src`` must
    also carry the prefix -- the import map alone cannot retarget them.
    """

    @pytest.mark.parametrize("page_id,path", _PAGES, ids=[p[0] for p in _PAGES])
    def test_alice_prefixes_head_assets_and_entrypoint(self, workspace_dir, page_id, path):
        with terminal_client(
            workspace_dir,
            patch.dict("os.environ", {"OSPREY_TERMINAL_USER": "alice"}),
        ) as c:
            body = c.get(path).text

            # A classic <script src> and a <link href> shared by every page.
            design = _versioned(c, "/design-system")
            assert f'src="/u/alice{design}/js/theme-boot.js"' in body
            assert f'href="/u/alice{_first_sheet(c, page_id)}"' in body
            # The un-prefixed root-absolute forms must not remain.
            assert f'src="{design}/js/theme-boot.js"' not in body
            assert f'href="{_first_sheet(c, page_id)}"' not in body

            entrypoint = _MODULE_ENTRYPOINTS[page_id]
            if entrypoint is not None:
                versioned = entrypoint.replace("/static", _versioned(c, "/static"), 1)
                assert f'src="/u/alice{versioned}"' in body
                assert f'src="{versioned}"' not in body

            # Every root-absolute asset link goes through ``prefixed()``, the
            # stylesheets included, not only the three named above.
            unprefixed = re.findall(r'(?:href|src)="/(?:static|design-system)/[^"]*"', body)
            assert unprefixed == []

    @pytest.mark.parametrize("page_id,path", _PAGES, ids=[p[0] for p in _PAGES])
    def test_empty_prefix_head_assets_and_entrypoint_unchanged(self, workspace_dir, page_id, path):
        with terminal_client(workspace_dir) as c:
            body = c.get(path).text

            design = _versioned(c, "/design-system")
            assert f'src="{design}/js/theme-boot.js"' in body
            assert f'href="{_first_sheet(c, page_id)}"' in body

            entrypoint = _MODULE_ENTRYPOINTS[page_id]
            if entrypoint is not None:
                versioned = entrypoint.replace("/static", _versioned(c, "/static"), 1)
                assert f'src="{versioned}"' in body


class TestPrefixEmptyWhenUnset:
    """Unset/empty ``OSPREY_TERMINAL_USER`` -> empty prefix, unchanged behavior."""

    # ``_PAGES`` is shared with the tests that resolve a page's entrypoint by id; this
    # one asserts on the prefix every page carries, so the id column is not read here.
    @pytest.mark.parametrize("page_id,path", _PAGES, ids=[p[0] for p in _PAGES])
    def test_empty_prefix_baked_into_every_page(self, workspace_dir, page_id, path):  # noqa: ARG002
        with terminal_client(workspace_dir) as c:
            resp = c.get(path)
            assert resp.status_code == 200
            body = resp.text

            assert 'window.__OSPREY_PREFIX__ = "";' in body
            for mount in ("/design-system", "/static"):
                target = f"{_versioned(c, mount)}/"
                assert f'"{mount}/": "{target}"' in body
                assert f'"{target}": "{target}"' in body
            assert "<base" not in body.lower()

            assert c.app.root_path == ""


# ---- The websocket route under a prefix ----


@pytest.fixture
def ws_client(workspace_dir, tmp_path, monkeypatch):
    """The app under ``/u/alice``, with no PTY behind it.

    ``mode=resume`` with an id that has no transcript on disk is answered
    ``transcript_missing`` before any spawn, so the frame the handshake test
    waits for always arrives and nothing is launched. The config turns the
    terminal on, without which the socket refuses before the handshake.
    """
    monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
    config = single_user_config(tmp_path / "_config")
    with terminal_client(
        workspace_dir, project_dir=str(tmp_path), config_path=str(config)
    ) as client:
        client.app.state.pty_registry._spawn_session = lambda *_a, **_kw: FakePtySession()
        yield client


class TestWebSocketUnderPrefix:
    """``/ws/terminal`` is a plain route, not a Mount: it is registered at its
    bare path only, which is the path nginx forwards after stripping the prefix."""

    def test_bare_ws_path_completes_handshake_under_prefix(self, ws_client):
        session_id = str(uuid.uuid4())
        url = f"/ws/terminal?session_id={session_id}&mode=resume"
        with ws_client.websocket_connect(url) as ws:
            ws.send_json({"type": "resize", "cols": 80, "rows": 24})
            msg = recv_json(ws, "transcript_missing")
            assert msg["session_id"] == session_id

    def test_literal_prefixed_ws_path_is_not_routed(self, ws_client):
        """The router closes an unmatched websocket with a normal close (1000);
        an auth or origin refusal would surface differently."""
        url = f"/u/alice/ws/terminal?session_id={uuid.uuid4()}&mode=resume"
        with pytest.raises(WebSocketDisconnect) as closed:
            with ws_client.websocket_connect(url):
                pass
        assert not isinstance(closed.value, WebSocketDenialResponse)
        assert closed.value.code == 1000
