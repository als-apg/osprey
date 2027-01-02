"""A direct client verifies a server by the certificates the environment names.

A project's image names the system bundle, with the site's own authority in it,
by ``SSL_CERT_FILE``. Refusing the environment's proxy must not refuse that too.
"""

from __future__ import annotations

import asyncio
import datetime
import http.client
import ipaddress
import shutil
import ssl
import subprocess
import threading
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from osprey.utils import direct_http
from osprey.utils.direct_httpx import DirectAsyncClient, DirectClient
from osprey.utils.websocket_dial import DirectConnect


class _Site(NamedTuple):
    """A site's authority, and the identity it signed for 127.0.0.1."""

    authority: Path
    server: ssl.SSLContext


def _name(common: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common)])


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> _Site:
    root = tmp_path_factory.mktemp("site")
    now = datetime.datetime.now(datetime.UTC)
    day = datetime.timedelta(days=1)
    signer = ec.generate_private_key(ec.SECP256R1())

    def certificate(
        subject: str, key: ec.EllipticCurvePrivateKey, *, authority: bool
    ) -> x509.Certificate:
        usage = dict.fromkeys(
            (
                "content_commitment",
                "key_encipherment",
                "data_encipherment",
                "key_agreement",
                "encipher_only",
                "decipher_only",
            ),
            False,
        )
        return (
            x509.CertificateBuilder()
            .subject_name(_name(subject))
            .issuer_name(_name("Site Authority"))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - day)
            .not_valid_after(now + day)
            .add_extension(x509.BasicConstraints(ca=authority, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True, key_cert_sign=authority, crl_sign=authority, **usage
                ),
                critical=True,
            )
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()),
                critical=False,
            )
            .add_extension(
                x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False,
            )
            .sign(signer, hashes.SHA256())
        )

    authority = root / "authority.pem"
    authority.write_bytes(
        certificate("Site Authority", signer, authority=True).public_bytes(
            serialization.Encoding.PEM
        )
    )
    key = ec.generate_private_key(ec.SECP256R1())
    identity = root / "server.pem"
    identity.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        + certificate("server", key, authority=False).public_bytes(serialization.Encoding.PEM)
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(identity)
    return _Site(authority, server)


@pytest.fixture
def https_url(site: _Site) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            """Keep the request log out of the test's output."""

    class Server(ThreadingHTTPServer):
        def handle_error(self, *_args: object) -> None:
            """A client that refuses the certificate hangs up, as the test asks."""

    with Server(("127.0.0.1", 0), Handler) as server:
        server.socket = site.server.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"https://127.0.0.1:{server.server_address[1]}/"
        finally:
            server.shutdown()


@pytest.fixture(autouse=True)
def _a_proxy_nobody_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client that asked the environment's proxy would fail here."""
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    direct_http._opener.cache_clear()


def _by_client(url: str) -> int:
    with DirectClient(timeout=10) as client:
        return client.get(url).status_code


def _by_async_client(url: str) -> int:
    async def get() -> int:
        async with DirectAsyncClient(timeout=10) as client:
            return (await client.get(url)).status_code

    return asyncio.run(get())


def _by_urllib(url: str) -> int:
    with direct_http.open_direct(urllib.request.Request(url), timeout=10) as response:
        return int(response.status)


_CLIENTS: dict[str, Callable[[str], int]] = {
    "httpx": _by_client,
    "httpx async": _by_async_client,
    "urllib": _by_urllib,
}


def _name_the_authority(variable: str, site: _Site, folder: Path) -> str:
    """The value of *variable* that names the site's authority."""
    if variable == "SSL_CERT_FILE":
        return str(site.authority)
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is not on PATH to hash a certificate folder")
    hashed = subprocess.run(
        [openssl, "x509", "-noout", "-subject_hash", "-in", str(site.authority)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    shutil.copy(site.authority, folder / f"{hashed}.0")
    return str(folder)


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
@pytest.mark.parametrize("client", _CLIENTS)
def test_an_authority_the_environment_names_is_trusted(
    client: str,
    variable: str,
    https_url: str,
    site: _Site,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(variable, _name_the_authority(variable, site, tmp_path))
    assert _CLIENTS[client](https_url) == http.client.OK


@pytest.mark.parametrize("client", _CLIENTS)
def test_an_authority_nothing_names_is_refused(client: str, https_url: str) -> None:
    with pytest.raises(Exception, match="CERTIFICATE_VERIFY_FAILED"):
        _CLIENTS[client](https_url)


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR", None])
def test_a_websocket_trusts_the_same_authority(
    variable: str | None, site: _Site, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from websockets.asyncio.server import serve

    if variable:
        monkeypatch.setenv(variable, _name_the_authority(variable, site, tmp_path))

    async def dial() -> str:
        async with serve(lambda peer: peer.send("hello"), "127.0.0.1", 0, ssl=site.server) as bound:
            port = bound.sockets[0].getsockname()[1]
            async with DirectConnect(f"wss://127.0.0.1:{port}/", follow_redirects=False) as peer:
                return str(await peer.recv())

    if variable:
        assert asyncio.run(dial()) == "hello"
    else:
        with pytest.raises(ssl.SSLCertVerificationError):
            asyncio.run(dial())
