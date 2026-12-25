"""The whole write path on the loopback, to try by hand and to test against.

A soft IOC, a sign-in system that asks no password, the write broker and the authorization
server, each a process of its own::

    python -m osprey_connectors_tests.v2.write_stand serve DIR   # until ctrl-C
    python -m osprey_connectors_tests.v2.write_stand try DIR     # in another terminal

``serve`` prints the page to open. ``try`` asks for an authorization, waits for somebody to
allow it on the page, and then writes what is typed.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from urllib.parse import parse_qs, urlencode, urlsplit

from joserfc import jwt
from joserfc.jwk import RSAKey

from osprey_connectors.v2.broker_writer import BrokerWriter
from osprey_connectors.v2.http import HttpService
from osprey_connectors.v2.signing import SigningKey
from osprey_connectors.v2.writer import Authorization, Span
from osprey_connectors_tests._harness._ports import hold_ports
from osprey_connectors_tests._soft_ioc import RecordSpec, SoftIOC, enum_record

RECORDS = [
    RecordSpec("MAGNET", "ao", {"VAL": "1", "PINI": "YES", "PREC": "3"}),
    RecordSpec("STEPPED", "ao", {"VAL": "0", "PINI": "YES", "PREC": "3"}),
    # Its server keeps it below 5, whatever is written.
    RecordSpec("CLAMPED", "ao", {"VAL": "0", "PINI": "YES", "DRVL": "0", "DRVH": "5"}),
    RecordSpec("UNLISTED", "ao", {"VAL": "0", "PINI": "YES"}),
    RecordSpec("FIXED", "ao", {"VAL": "0", "PINI": "YES"}),
    RecordSpec("COUNT", "longout", {"VAL": "0", "PINI": "YES"}),
    RecordSpec("TEXT", "stringout", {"VAL": "hello", "PINI": "YES"}),
    RecordSpec("ARRAY", "waveform", {"FTVL": "DOUBLE", "NELM": "5"}),
    enum_record("STATE", ["Off", "On", "Fault"], 0),
]

LIMITS: dict[str, object] = {
    "_comment": "the write stand",
    "MAGNET": {"writable": True, "min_value": 0, "max_value": 10},
    "STEPPED": {"writable": True, "min_value": 0, "max_value": 100, "max_step": 2},
    "CLAMPED": {"writable": True, "min_value": 0, "max_value": 10},
    "FIXED": {"writable": False},
    "COUNT": {"writable": True},
    "TEXT": {"writable": True},
    "ARRAY": {"writable": True},
    "STATE": {"writable": True},
}


#: What an interface that follows the authorization server logs in with.
TOKEN = "stand-token"


class Provider:
    """An OpenID Connect provider that believes whoever says who they are."""

    def __init__(self, people: tuple[str, ...] = ("alice", "bob", "rita")) -> None:
        self.people = people
        self._key = RSAKey.generate_key(2048, {"kid": "stand", "use": "sig", "alg": "RS256"})
        self._codes: dict[str, dict[str, str]] = {}
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                url = urlsplit(self.path)
                query = {name: values[0] for name, values in parse_qs(url.query).items()}
                if url.path == "/.well-known/openid-configuration":
                    self._json(provider.metadata())
                elif url.path == "/keys":
                    self._json({"keys": [provider._key.as_dict(private=False)]})
                elif url.path == "/sign-in" and "person" in query:
                    code = secrets.token_hex(8)
                    provider._codes[code] = query
                    back = urlencode({"code": code, "state": query["state"]})
                    self.send_response(302)
                    self.send_header("Location", f"{query['redirect_uri']}?{back}")
                    self.end_headers()
                elif url.path == "/sign-in":
                    links = "".join(
                        f'<p><a href="?{escape(urlencode({**query, "person": name}))}">{name}</a>'
                        for name in provider.people
                    )
                    self._send(f"<title>Sign in</title><h1>Who are you?</h1>{links}", "text/html")
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                sent = self.rfile.read(int(self.headers["Content-Length"])).decode()
                asked = provider._codes.pop(parse_qs(sent)["code"][0])
                now = int(time.time())
                claims = {
                    "iss": provider.url,
                    "sub": asked["person"],
                    "aud": asked["client_id"],
                    "nonce": asked["nonce"],
                    "iat": now,
                    "exp": now + 300,
                }
                token = jwt.encode({"alg": "RS256", "kid": "stand"}, claims, provider._key)
                self._json({"access_token": "none", "token_type": "Bearer", "id_token": token})

            def _json(self, reply: object) -> None:
                self._send(json.dumps(reply), "application/json")

            def _send(self, text: str, kind: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def metadata(self) -> dict[str, object]:
        return {
            "issuer": self.url,
            "authorization_endpoint": f"{self.url}/sign-in",
            "token_endpoint": f"{self.url}/token",
            "jwks_uri": f"{self.url}/keys",
            "id_token_signing_alg_values_supported": ["RS256"],
        }

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


class Stand:
    """Everything, running, with its files in *home*. ``writers`` may sign; rita may not."""

    def __init__(self, home: Path, *, pv_access: bool = False) -> None:
        self.home = home
        self.ioc = SoftIOC(RECORDS)
        self.provider = Provider()
        broker_port, server_port = hold_ports(2)
        self.broker_url = f"http://127.0.0.1:{broker_port}"
        self.server_url = f"http://127.0.0.1:{server_port}"
        self.key = SigningKey(home / "server.key")
        self.settings: dict[str, object] = {
            "url": self.server_url,
            "broker": {"url": self.broker_url},
            "provider": {
                "issuer": {"url": self.provider.url},
                "client_id": "stand",
                "client_secret_env": "STAND_SECRET",
            },
            "writers": ["alice", "bob"],
            "signing_key": str(home / "server.key"),
            "session_secret_env": "STAND_SECRET",
            "watch_token_env": "STAND_TOKEN",
            "longest_period_s": 3600,
            "log": str(home / "server.jsonl"),
            "host": "127.0.0.1",
            "port": server_port,
        }
        port = self.ioc.ports.pva_broadcast if pv_access else self.ioc.ports.ca_server
        self._broker_settings = {
            "machine": "STAND",
            "protocol": "pv_access" if pv_access else "channel_access",
            "network": {"addresses": [f"127.0.0.1:{port}"]},
            "limits": str(home / "limits.json"),
            "trusted_key": self.key.public,
            "log": str(home / "broker.jsonl"),
            "channel_deadline_s": 3.0,
            "host": "127.0.0.1",
            "port": broker_port,
        }
        self.broker: subprocess.Popen[bytes] | None = None
        self.server: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Stand:
        (self.home / "limits.json").write_text(json.dumps(LIMITS))
        (self.home / "broker.json").write_text(json.dumps(self._broker_settings))
        self.save()
        where = {"server": self.server_url, "broker": self.broker_url}
        (self.home / "stand.json").write_text(json.dumps(where))
        try:
            self.ioc.start()
            self.start_broker()
            self.start_server()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for process in (self.server, self.broker):
            end(process)
        self.ioc.stop()
        self.provider.close()

    def save(self) -> None:
        """Write the authorization server's settings."""
        (self.home / "server.json").write_text(json.dumps(self.settings))

    def start_broker(self) -> None:
        self.broker = self._start("broker_server", "broker", self.broker_url)

    def start_server(self) -> None:
        self.server = self._start("authorization_server", "server", self.server_url)

    def _start(self, module: str, name: str, url: str) -> subprocess.Popen[bytes]:
        output = self.home / f"{name}.out"
        with output.open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", f"osprey_connectors.v2.{module}", f"{name}.json"],
                cwd=self.home,
                env={**os.environ, "STAND_SECRET": "only on the loopback", "STAND_TOKEN": TOKEN},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        end_by = time.monotonic() + 60
        port = int(url.rpartition(":")[2])
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                return process
            except OSError:
                if process.poll() is not None or time.monotonic() > end_by:
                    end(process)
                    raise RuntimeError(f"{module} did not start:\n{output.read_text()}") from None
                time.sleep(0.05)

    def writer(self, login: str = "login") -> BrokerWriter:
        """A program of *login*: those of one login share its key."""
        return client(self.home, login)


def end(process: subprocess.Popen[bytes] | None) -> None:
    if process is not None and process.poll() is None:
        process.kill()
        process.wait()


def client(home: Path, login: str) -> BrokerWriter:
    where = json.loads((home / "stand.json").read_text())
    return BrokerWriter(
        HttpService(url=where["server"]), HttpService(url=where["broker"]), home / f"{login}.key"
    )


def _serve(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with Stand(home) as stand:
        print(f"Open {stand.server_url} and sign in as alice, who may allow writes.")
        print("rita may only look and stop. Ctrl-C ends it all.", flush=True)
        signal.sigwait({signal.SIGINT, signal.SIGTERM})


async def _try(home: Path) -> None:
    writer = client(home, "login")
    print("Asking for MAGNET, 0 to 8, and STATE, for ten minutes. Allow it on the page.")
    granted = await writer.authorize(
        {"MAGNET": Span(low=0, high=8), "STATE": ("Off", "On")},
        purpose="trying the write stand",
        period_s=600,
        deadline=600,
    )
    print(granted)
    if not isinstance(granted, Authorization):
        return
    print("Type CHANNEL VALUE, for example MAGNET 3.5 or STATE On. An empty line ends.")
    while line := (await asyncio.to_thread(input, "> ")).strip():
        channel, _, text = line.partition(" ")
        try:
            value: float | str = float(text)
        except ValueError:
            value = text
        print(await writer.write(granted, {channel: value}, deadline=20))


if __name__ == "__main__":
    what, where = sys.argv[1], Path(sys.argv[2]).resolve()
    if what == "serve":
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        _serve(where)
    else:
        asyncio.run(_try(where))
