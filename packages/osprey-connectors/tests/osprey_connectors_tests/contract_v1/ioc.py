"""A soft IOC on loopback for this package, and a reader of it that is not the connector.

The package needs a real IOC to write to, and a way to see what the IOC holds
that does not go through the connector a test is pinning. :class:`SoftIOC` is
``python -m epicscorelibs.ioc`` serving one ``ao`` setpoint record per name,
on four ports held for the process; :meth:`SoftIOC.get` reads a record over
pvAccess through a client context of its own (``p4p``), while the connectors
write over Channel Access. A put the connector only pretends to send, or a read
it answers from memory, is therefore seen.

This is a copy, cut to what the package needs, of the test tree's own soft-IOC
fixture and port reservation (``osprey_connectors_tests`` helpers). It is copied
rather than imported because the port reservation sits in a test-tree package
whose ``__init__`` imports helpers that reach private connector names; this
package must import none of them (``test_public_only.py``). The reservation
takes the same lock files in the same directory as the test tree's, so the two
never hand out the same port.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import fcntl
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Where reservations start, and the blocks fixed stacks and other tests pin.
#: The same values as the test tree's port reservation, so the two agree.
PORT_FLOOR = 20000
BOOKED_BLOCKS: tuple[range, ...] = (
    range(20000, 26700),
    range(27100, 27300),
    range(28180, 28181),
    range(29000, 32000),
    range(40000, 41000),
    range(42000, 43000),
    range(47000, 48000),
)
#: The host-wide directory every test process locks its ports in.
LOCK_DIR = Path("/tmp/osprey-test-ports")
#: The first port the kernel hands to ``bind(0)`` on macOS unless configured.
MACOS_EPHEMERAL_START = 49152

#: Seconds an IOC may take to print its ready line before it counts as dead.
READY_TIMEOUT_S = 60.0
READY_LINE = "IOC Running"

#: Lock descriptors held until the process exits, one per reserved port.
HELD_LOCKS: list[int] = []


def _close_held() -> None:
    for fd in HELD_LOCKS:
        with contextlib.suppress(OSError):
            os.close(fd)


atexit.register(_close_held)


def ephemeral_start() -> int:
    """The first port of the kernel's ephemeral range (reservations stay below it)."""
    try:
        if sys.platform.startswith("linux"):
            return int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "net.inet.ip.portrange.first"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout
            return int(out.strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return MACOS_EPHEMERAL_START


def _lock(port: int) -> int | None:
    LOCK_DIR.mkdir(exist_ok=True)
    with contextlib.suppress(PermissionError):
        LOCK_DIR.chmod(0o1777)
    fd = os.open(LOCK_DIR / f"{port}.lock", os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return None
        raise
    return fd


def _bindable(port: int) -> bool:
    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
        with socket.socket(socket.AF_INET, kind) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                return False
    return True


def reserve_ports(count: int) -> list[int]:
    """*count* distinct loopback ports, free for TCP and UDP, held until the process exits."""
    candidates = [
        port
        for port in range(PORT_FLOOR, ephemeral_start())
        if not any(port in block for block in BOOKED_BLOCKS)
    ]
    start = random.randrange(len(candidates))
    picked: list[int] = []
    for port in candidates[start:] + candidates[:start]:
        fd = _lock(port)
        if fd is None:
            continue
        if not _bindable(port):
            os.close(fd)
            continue
        HELD_LOCKS.append(fd)
        picked.append(port)
        if len(picked) == count:
            return picked
    raise RuntimeError(f"only {len(picked)} of {count} loopback ports could be reserved")


@dataclass(frozen=True)
class Ports:
    """The four ports one IOC owns."""

    ca_server: int
    pva_server: int
    pva_broadcast: int
    ca_repeater: int


class SoftIOC:
    """One soft IOC serving an ``ao`` setpoint per name, each starting at its value.

    Every record clamps a put to ``[-drive_limit, drive_limit]`` (``DRVL``/``DRVH``),
    so a put past it is held at the bound, as a real setpoint's drive range does.
    """

    def __init__(self, records: Mapping[str, float], *, drive_limit: float = 100.0) -> None:
        self.records = dict(records)
        self.drive_limit = drive_limit
        self.ports = Ports(*reserve_ports(4))
        self.workdir = Path(tempfile.mkdtemp(prefix="contract-v1-ioc-"))
        self.lines: list[str] = []
        self.process: subprocess.Popen[str] | None = None
        self.reader: Any = None

    @property
    def host(self) -> str:
        return "127.0.0.1"

    def endpoint(self) -> dict[str, Any]:
        """The gateway entry a ``control_system`` connector block names this IOC with."""
        return {"address": self.host, "port": self.ports.ca_server, "use_name_server": False}

    def db_text(self) -> str:
        fields = "".join(
            f'    field({key}, "{value}")\n'
            for key, value in (
                ("PREC", "3"),
                ("DRVL", repr(-self.drive_limit)),
                ("DRVH", repr(self.drive_limit)),
                ("UDFS", "NO_ALARM"),
                ("PINI", "YES"),
            )
        )
        return "".join(
            f'record(ao, "{name}") {{\n    field(VAL, "{value!r}")\n{fields}}}\n'
            for name, value in self.records.items()
        )

    def server_env(self) -> dict[str, str]:
        p = self.ports
        return {
            "EPICS_CAS_SERVER_PORT": str(p.ca_server),
            "EPICS_CAS_INTF_ADDR_LIST": self.host,
            "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CAS_BEACON_ADDR_LIST": "",
            "EPICS_PVAS_SERVER_PORT": str(p.pva_server),
            "EPICS_PVAS_BROADCAST_PORT": str(p.pva_broadcast),
            "EPICS_PVAS_INTF_ADDR_LIST": self.host,
            "EPICS_PVAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_PVAS_BEACON_ADDR_LIST": "",
            "EPICS_CA_REPEATER_PORT": str(p.ca_repeater),
            "EPICS_CA_SERVER_PORT": str(p.ca_server),
            "EPICS_CA_AUTO_ADDR_LIST": "NO",
            "EPICS_CA_ADDR_LIST": "",
            "EPICS_PVA_SERVER_PORT": str(p.pva_server),
            "EPICS_PVA_BROADCAST_PORT": str(p.pva_broadcast),
            "EPICS_PVA_AUTO_ADDR_LIST": "NO",
            "EPICS_PVA_ADDR_LIST": "",
        }

    def start(self) -> SoftIOC:
        db = self.workdir / "contract_v1.db"
        db.write_text(self.db_text(), encoding="utf-8")
        environment = {k: v for k, v in os.environ.items() if not k.startswith("EPICS_")}
        self.process = subprocess.Popen(
            [sys.executable, "-m", "epicscorelibs.ioc", "-d", str(db)],
            stdin=subprocess.PIPE,  # the IOC shell reads it; an open stdin keeps the IOC up
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**environment, **self.server_env()},
            cwd=self.workdir,
            start_new_session=True,
        )
        ready = threading.Event()

        def drain(process: subprocess.Popen[str]) -> None:
            assert process.stdout is not None
            # stop() closes the pipe under this thread: that ends the drain, quietly.
            with contextlib.suppress(ValueError, OSError):
                for line in process.stdout:
                    self.lines.append(line)
                    if READY_LINE in line:
                        ready.set()

        threading.Thread(target=drain, args=(self.process,), daemon=True).start()
        deadline = time.monotonic() + READY_TIMEOUT_S
        while not ready.wait(0.05):
            if self.process.poll() is not None or time.monotonic() >= deadline:
                self.stop()
                raise RuntimeError("soft IOC did not start:\n" + "".join(self.lines))
        return self

    def stop(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5.0)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
        shutil.rmtree(self.workdir, ignore_errors=True)

    def get(self, name: str) -> float:
        """What the IOC holds for *name*, read over pvAccess by a client of this IOC alone."""
        if self.reader is None:
            from p4p.client.thread import Context

            p = self.ports
            self.reader = Context(
                "pva",
                conf={
                    "EPICS_PVA_ADDR_LIST": self.host,
                    "EPICS_PVA_AUTO_ADDR_LIST": "NO",
                    "EPICS_PVA_SERVER_PORT": str(p.pva_server),
                    "EPICS_PVA_BROADCAST_PORT": str(p.pva_broadcast),
                },
                useenv=False,
            )
        return float(self.reader.get(name, timeout=10.0))

    def await_value(self, name: str, value: float, *, within_s: float = 10.0) -> float:
        """What the IOC holds for *name* once it holds *value*, or at *within_s*.

        For a write nobody confirmed: the put is in flight when the call returns,
        so the IOC is read until the value lands. Returns the last read either
        way; the caller asserts on it.
        """
        deadline = time.monotonic() + within_s
        held = self.get(name)
        while abs(held - value) > 1e-9 * max(1.0, abs(value)) and time.monotonic() < deadline:
            time.sleep(0.05)
            held = self.get(name)
        return held

    def __enter__(self) -> SoftIOC:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
