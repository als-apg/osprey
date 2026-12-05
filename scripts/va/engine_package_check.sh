#!/usr/bin/env bash
# Container lane for a machine's declared engine packages.
#
# Scaffolds a deployment that mounts a machine repository whose
# simulation/engines.yaml declares engine packages -- the compiled linac kernel
# and the linac engine plug-in from tests/fixtures/engine_machine, plus the
# full-hook fixture engine from tests/fixtures/engines/full_hook declared
# beside them -- then builds it, serves it and refuses what it must refuse.
# Every engine call runs in the engine image: the image is the one engine
# runtime, at build time and at serve time.
#
# What the lane asserts, and why each assertion is not vacuous:
#
#   1. `osprey build --dev` builds the engine image and records it in the
#      render's engine-packages.json, naming the linac and full_hook engines.
#      The record is written only after the image's own inventory answered the
#      declaration, so a build that skipped the engine layer cannot pass.
#   2. A second `osprey build --dev` recompiles nothing: its engine-image
#      build output holds no compile and no install of the engine packages,
#      and the image it binds has the layers the first build produced. The
#      kernel is a C extension built by meson; a rebuild of it writes a new
#      layer, so a cache miss anywhere in the engine stages changes them.
#   3. `osprey up -d --dev` serves the fixture model: a write to the first
#      corrector's setpoint moves a monitor readback downstream of it. The
#      readings are taken before the write, so a model that never ran (all
#      readbacks frozen) fails.
#   4. The full-hook engine builds and renders, in the engine image, the same
#      facility file and view files it builds and renders in process. The
#      routed leg runs in a Python where the engine is not installed, so an
#      engine lookup that did not cross into the image fails the leg.
#   5. `model_response_matrix` answers for the linac model through the host
#      SDK and through the python executor's tool, with the same matrix, every
#      corrector solved and the matrix not all zero. The linac engine is not
#      installed on the host, so an answer can only have come from the
#      deployment's model_solver.
#   6. `OSPREY_VA_IMAGE=<bundled-only image> osprey up` is refused naming the
#      image and the engines it does not carry. The bundled-only image is built
#      from this checkout's own VA context, staged without a declaration.
#   7. A declared pin that would move a distribution the image carries is
#      refused, naming the carried version and the pinned one.
#   8. A declared pin younger than seven days is refused naming the rule. The
#      pin is served by a PEP 700 index this lane starts (upload-time = now,
#      every other project passed through from PyPI), reached from the image
#      build through the host gateway as the site package index. The index is
#      probed from a container before the build, so an unreachable index fails
#      as unreachable rather than as a refusal; the resolver must say the
#      upload-time cutoff filtered the pin out, so no other install failure
#      passes; and case 9 installs through the same index and CA.
#   9. A release-path build -- no --dev, so no lock and no dev wheel; the
#      framework wheels this checkout builds are served as a pinned release
#      from the lane index -- installs and serves the fixture (step 3 again).
#
# The lane fails, never skips: a case that cannot run is a FATAL.
#
# Usage:
#   scripts/va/engine_package_check.sh
#
# Environment:
#   VENV_PY                  Python with this checkout installed
#                            (default: <checkout>/.venv/bin/python)
#   ENGINE_LANE_WORKDIR      Scratch directory (default: a fresh mktemp -d)
#   ENGINE_LANE_PORT_BASE    Port block of the deployment (default 22600)
#   ENGINE_LANE_INDEX_HOST   Host address a build container reaches the lane
#                            index at (default: the bridge gateway on Linux,
#                            192.168.5.2 -- the VM's host -- elsewhere)
#   ENGINE_LANE_INDEX_NAME   DNS name of that address the index is served
#                            under (default <address>.sslip.io)
#   ENGINE_LANE_INDEX_BIND   Address the lane index listens on (default: the
#                            index host on Linux, 127.0.0.1 elsewhere)
#   ENGINE_LANE_INDEX_PORT   Port of the lane index (default PORT_BASE+90)
#   ENGINE_LANE_CASES        Space-separated cases to run (default: all of
#                            build rebuild serve parity matrix bundled
#                            carried young release)
#   BOOT_TIMEOUT_SECS        Seconds to wait for the VA to serve (default 300)
#   The container runtime is decided by osprey.deployment.runtime_helper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_PY="${VENV_PY:-${WORKTREE_ROOT}/.venv/bin/python}"
OSPREY_BIN="$(dirname "${VENV_PY}")/osprey"
PORT_BASE="${ENGINE_LANE_PORT_BASE:-22600}"
VA_CA_PORT=$((PORT_BASE + 64))
INDEX_PORT="${ENGINE_LANE_INDEX_PORT:-$((PORT_BASE + 90))}"
BOOT_TIMEOUT_SECS="${BOOT_TIMEOUT_SECS:-300}"
CASES="${ENGINE_LANE_CASES:-build rebuild serve parity matrix bundled carried young release}"
PROJECT="engine-lane"
BUNDLED_IMAGE="osprey-engine-lane-bundled-only:lane"
PROBE_DIST="lane-young-probe"
PROBE_IMAGE="python:3.11-slim"

fatal() {
    echo "FATAL: $*" >&2
    exit 1
}

[[ -x "${VENV_PY}" ]] || fatal "no Python at ${VENV_PY}; set VENV_PY"
[[ -x "${OSPREY_BIN}" ]] || fatal "no osprey console script beside ${VENV_PY}"
RUNTIME="$("${VENV_PY}" -m osprey.deployment.runtime_helper --build)" || exit 1

WORK="${ENGINE_LANE_WORKDIR:-$(mktemp -d)}"
mkdir -p "${WORK}"
WORK="$(cd "${WORK}" && pwd)"
DEPLOY="${WORK}/${PROJECT}"
MACHINE="${DEPLOY}/machine"
INDEX_DIR="${WORK}/index"
INDEX_PID=""

wants() {
    [[ " ${CASES} " == *" $1 "* ]]
}

cleanup() {
    local rc=$?
    if [[ -n "${INDEX_PID}" ]]; then
        kill "${INDEX_PID}" 2>/dev/null || true
    fi
    if [[ -f "${DEPLOY}/profile.yml" ]]; then
        (cd "${DEPLOY}" && "${OSPREY_BIN}" down >/dev/null 2>&1) || true
    fi
    "${RUNTIME}" image rm -f "${BUNDLED_IMAGE}" >/dev/null 2>&1 || true
    # Every image the dev and release builds tagged for the project. Their
    # untagged predecessors stay (no prune here: other stacks share the host);
    # `docker image prune` reclaims them.
    "${RUNTIME}" images --format '{{.Repository}}:{{.Tag}}' "${PROJECT}-*" 2>/dev/null |
        xargs "${RUNTIME}" image rm -f >/dev/null 2>&1 || true
    exit "${rc}"
}
trap cleanup EXIT

# The checkout's own test helpers, importable the way pytest's pythonpath makes them.
HOST_PYTHONPATH="${WORKTREE_ROOT}:${WORKTREE_ROOT}/packages/osprey-connectors/tests:${WORKTREE_ROOT}/packages/osprey-facility/tests${PYTHONPATH:+:${PYTHONPATH}}"

# Run a python payload on the host, read from stdin. Each payload ends by
# printing an `OK:` line: a heredoc that never arrived exits 0 having run
# nothing, and the missing sentinel is what catches it.
host_py() {
    local out rc
    set +e
    out="$(cd "${WORKTREE_ROOT}" && PYTHONPATH="${HOST_PYTHONPATH}" "${VENV_PY}" - "$@")"
    rc=$?
    set -e
    printf '%s\n' "${out}"
    [[ ${rc} -eq 0 ]] || return "${rc}"
    printf '%s' "${out}" | grep -q '^OK: ' || {
        echo "FATAL: the host payload printed no OK sentinel, so it did not run" >&2
        return 1
    }
}

# osprey in the deployment, its whole output kept in $1 (a log path).
osprey_in_deploy() {
    local log="$1"
    shift
    set +e
    (cd "${DEPLOY}" && "${OSPREY_BIN}" "$@") >"${log}" 2>&1
    local rc=$?
    set -e
    return "${rc}"
}

render_root() {
    local record
    record="$(find "${DEPLOY}/build" -name engine-packages.json -print -quit 2>/dev/null)"
    [[ -n "${record}" ]] || fatal "no engine-packages.json under ${DEPLOY}/build"
    dirname "${record}"
}

record_field() {
    "${VENV_PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "$(render_root)/engine-packages.json" "$1"
}

# The image's layer digests. Content-addressed, so a rebuild of any layer --
# a recompiled kernel among them -- changes the list, while a fully cached
# build reproduces it. (The image id is no such signal: under an image store
# that keeps build attestations it moves on every build.)
image_layers() {
    "${RUNTIME}" image inspect -f '{{json .RootFS.Layers}}' "$1"
}

# The newest engine-image build output `osprey build` spooled. A step's own
# output lines read `#<step> <seconds> <text>`; the step's command, echoed
# above them, never starts that way.
latest_engine_spool() {
    ls -t "${DEPLOY}"/var/logs/build-engine-image-*.log 2>/dev/null | head -1
}

# Commit the machine repository: the seven-day cutoff is taken from the commit
# that last touched simulation/engines.yaml.
commit_machine() {
    git -C "${MACHINE}" add -A
    git -C "${MACHINE}" diff --cached --quiet && return 0
    git -C "${MACHINE}" -c user.email=lane@example.com -c user.name=lane \
        commit -qm "$1"
}

# ---------------------------------------------------------------------------
# Scaffold: a machine repository holding the fixture machine, mounted by a
# deployment as a nested clone at machine/.
# ---------------------------------------------------------------------------
scaffold() {
    rm -rf "${DEPLOY}"
    mkdir -p "${MACHINE}/facility" "${DEPLOY}/facility"
    cp -R "${WORKTREE_ROOT}/tests/fixtures/engine_machine/." "${MACHINE}/facility/"
    cp -R "${WORKTREE_ROOT}/tests/fixtures/engines/full_hook" \
        "${MACHINE}/facility/engines/full_hook"
    cat >"${MACHINE}/facility/identity.yaml" <<'YAML'
code: el
name: Engine Lane Machine
description: A straight linac on a compiled engine, for the engine-package container lane.
YAML
    cat >>"${MACHINE}/facility/simulation/engines.yaml" <<'YAML'
  - path: engines/full_hook
YAML
    # A ring on the full-hook engine beside the linac: the measured tree the
    # in-process parity proof builds, its models and records added to the
    # machine's, its measurement file given the step a response is solved at.
    host_py "${MACHINE}/facility" <<'PY'
import copy, sys
from pathlib import Path
import yaml
from osprey.apps.sdk.testing import write_tree
from tests.facility.test_engine_route_parity import parity_tree

facility = Path(sys.argv[1])
tree = copy.deepcopy(parity_tree())
tree["simulation/measurement/SR.yaml"]["corrector_delta"] = 1.0e-05
for rel in [k for k, v in tree.items() if isinstance(v, list) and (facility / k).is_file()]:
    tree[rel] = yaml.safe_load((facility / rel).read_text(encoding="utf-8")) + tree[rel]
write_tree(facility, tree)
print(f"OK: the full-hook ring merged into {facility}")
PY
    git -C "${MACHINE}" init -q
    commit_machine "the machine"
    git -C "${MACHINE}" tag v1.0.0

    : >"${DEPLOY}/facility/.gitkeep"
    cat >"${DEPLOY}/profile.yml" <<YAML
extends: hello-world
name: Engine Lane
project_name: ${PROJECT}
machine: machine/facility
port_base: ${PORT_BASE}

virtual_accelerator:
  port: ${VA_CA_PORT}

# An archive the deployment does not stand up: the lane is about the engines,
# and a VA paired with the mock archiver is refused.
config:
  control_system.connector.virtual_accelerator.serving: served
  archiver.type: epics_archiver
  archiver.settings.url: http://localhost:$((PORT_BASE + 95))
YAML
    cat >"${DEPLOY}/.env" <<'ENV'
ALS_APG_API_KEY=placeholder-engine-lane-calls-no-model
ANTHROPIC_API_KEY=placeholder-engine-lane-calls-no-model
CBORG_API_KEY=placeholder-engine-lane-calls-no-model
ENV
}

build_dev() {
    osprey_in_deploy "$1" build --repo "${DEPLOY}" --skip-deps --skip-lifecycle --dev
}

# ---------------------------------------------------------------------------
# Channel Access, from the host, through aioca: wait for the model, write the
# first corrector, and require a downstream monitor to move.
# ---------------------------------------------------------------------------
ca_readback_moves() {
    EPICS_CA_NAME_SERVERS="localhost:${VA_CA_PORT}" EPICS_CA_AUTO_ADDR_LIST=NO \
        EPICS_CA_ADDR_LIST="" host_py "${BOOT_TIMEOUT_SECS}" <<'PY'
import asyncio, sys, time
import aioca

MONITORS = ["LN:BPM1:POSITION:X", "LN:BPM2:POSITION:X", "LN:BPM3:POSITION:X"]
SP = "LN:HCM1:KICK:SP"

async def main() -> None:
    deadline = time.monotonic() + float(sys.argv[1])
    while True:
        try:
            before = [float(v) for v in await aioca.caget(MONITORS, timeout=5)]
            kick = float(await aioca.caget(SP, timeout=5))
            break
        except Exception as exc:  # the VA is still starting
            if time.monotonic() > deadline:
                raise SystemExit(f"FATAL: the VA never served {MONITORS}: {exc}")
            await asyncio.sleep(3)
    await aioca.caput(SP, kick + 0.5, wait=True, timeout=10)
    moved_by = 0.0
    end = time.monotonic() + 60
    while time.monotonic() < end:
        after = [float(v) for v in await aioca.caget(MONITORS, timeout=5)]
        moved_by = max(abs(a - b) for a, b in zip(after, before))
        if moved_by > 1e-9:
            break
        await asyncio.sleep(1)
    if moved_by <= 1e-9:
        raise SystemExit(f"FATAL: no monitor moved after {SP} += 0.5: {before}")
    print(f"OK: a monitor moved by {moved_by:g} after {SP} += 0.5")

asyncio.run(main())
PY
}

# ---------------------------------------------------------------------------
# The lane index: PEP 691 JSON with PEP 700 upload-time. Projects with wheels
# under <dir>/<age>/ are served from there (age `young` = uploaded now, `old`
# = uploaded long ago); every other project is passed through from PyPI.
# ---------------------------------------------------------------------------
start_index() {
    mkdir -p "${INDEX_DIR}/young" "${INDEX_DIR}/old"
    cat >"${INDEX_DIR}/server.py" <<'PY'
import datetime, hashlib, http.server, json, re, sys, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1])
PORT = int(sys.argv[2])
JSON = "application/vnd.pypi.simple.v1+json"
OLD = "2020-01-01T00:00:00.000000Z"

def norm(name): return re.sub(r"[-_.]+", "-", name).lower()

def local(project):
    files = []
    for age in ("young", "old"):
        for wheel in sorted((ROOT / age).glob("*.whl")):
            if norm(wheel.name.split("-")[0]) == project:
                stamp = (datetime.datetime.now(datetime.timezone.utc)
                         .strftime("%Y-%m-%dT%H:%M:%S.%fZ") if age == "young" else OLD)
                files.append({"filename": wheel.name, "url": f"/files/{age}/{wheel.name}",
                              "hashes": {"sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()},
                              "upload-time": stamp})
    return files

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
    def do_HEAD(self):
        self.do_GET()
    def do_GET(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if len(parts) == 3 and parts[0] == "files":
            path = ROOT / parts[1] / parts[2]
            if path.is_file():
                return self.send(200, path.read_bytes(), "application/octet-stream")
            return self.send(404, b"", "text/plain")
        if len(parts) == 2 and parts[0] == "simple":
            project = norm(parts[1])
            files = local(project)
            if files:
                body = {"meta": {"api-version": "1.1"}, "name": project, "files": files}
                return self.send(200, json.dumps(body).encode(), JSON)
            req = urllib.request.Request(f"https://pypi.org/simple/{project}/",
                                         headers={"Accept": JSON})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return self.send(200, resp.read(), JSON)
            except urllib.error.HTTPError as exc:
                return self.send(exc.code, b"", "text/plain")
        return self.send(404, b"", "text/plain")

import ssl
tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
tls.load_cert_chain(ROOT / "tls" / "server.crt", ROOT / "tls" / "server.key")

class TLSServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # The handshake runs in the connection's own thread, under a timeout, so
    # one stalled client never holds up the others.
    def finish_request(self, request, client_address):
        request.settimeout(60)
        conn = tls.wrap_socket(request, server_side=True)
        try:
            self.RequestHandlerClass(conn, client_address, self)
        finally:
            conn.close()

TLSServer((sys.argv[3], PORT), Handler).serve_forever()
PY
    # The young probe: a pure wheel written by hand, so nothing is fetched to make it.
    host_py "${INDEX_DIR}/young" "${PROBE_DIST}" <<'PY'
import base64, hashlib, sys, zipfile
from pathlib import Path
out, dist = Path(sys.argv[1]), sys.argv[2]
mod, ver = dist.replace("-", "_"), "1.0.0"
info = f"{mod}-{ver}.dist-info"
files = {
    f"{mod}/__init__.py": "",
    f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {dist}\nVersion: {ver}\n",
    f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: lane\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
}
record = []
for name, text in files.items():
    digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
    record.append(f"{name},sha256={digest},{len(text.encode())}")
record.append(f"{info}/RECORD,,")
with zipfile.ZipFile(out / f"{mod}-{ver}-py3-none-any.whl", "w") as wheel:
    for name, text in files.items():
        wheel.writestr(name, text)
    wheel.writestr(f"{info}/RECORD", "\n".join(record) + "\n")
print("OK: probe wheel written")
PY
    local host="${ENGINE_LANE_INDEX_HOST:-}"
    if [[ -z "${host}" ]]; then
        if [[ "$(uname -s)" == "Linux" ]]; then
            host="$("${RUNTIME}" network inspect bridge \
                -f '{{(index .IPAM.Config 0).Gateway}}')"
        else
            host="192.168.5.2"
        fi
    fi
    # Served over TLS under a CA of the lane's own, handed to the image build
    # as the site CA: pip refuses a plain-http index it is not told to trust,
    # and a site index behind a site CA is the shape a facility has.
    local tls="${INDEX_DIR}/tls"
    mkdir -p "${tls}"
    openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj "/CN=osprey-engine-lane-ca" \
        -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign" \
        -keyout "${tls}/ca.key" -out "${tls}/ca.crt" >/dev/null 2>&1 ||
        fatal "openssl could not make the lane CA"
    # Reached by a name, not the bare address: pip verifying TLS against a bare
    # IP sends no server name and refuses. The name resolves to the address
    # through public wildcard DNS unless ENGINE_LANE_INDEX_NAME names another.
    local name="${ENGINE_LANE_INDEX_NAME:-${host}.sslip.io}"
    openssl req -newkey rsa:2048 -nodes -subj "/CN=${name}" \
        -keyout "${tls}/server.key" -out "${tls}/server.csr" >/dev/null 2>&1 ||
        fatal "openssl could not make the index key"
    printf 'subjectAltName=DNS:%s,IP:%s\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n' \
        "${name}" "${host}" >"${tls}/server.ext"
    openssl x509 -req -in "${tls}/server.csr" -CA "${tls}/ca.crt" -CAkey "${tls}/ca.key" \
        -CAcreateserial -days 2 -extfile "${tls}/server.ext" -out "${tls}/server.crt" \
        >/dev/null 2>&1 || fatal "openssl could not sign the index certificate"
    INDEX_CA="${tls}/ca.crt"

    # Bound to the one address a build container reaches the host by: the
    # bridge gateway on Linux; loopback where the runtime's VM forwards its
    # host address there (Colima, Docker Desktop). It is an open PyPI proxy,
    # so it never listens on every interface.
    local bind="${ENGINE_LANE_INDEX_BIND:-}"
    if [[ -z "${bind}" ]]; then
        if [[ "$(uname -s)" == "Linux" ]]; then bind="${host}"; else bind="127.0.0.1"; fi
    fi
    "${VENV_PY}" "${INDEX_DIR}/server.py" "${INDEX_DIR}" "${INDEX_PORT}" "${bind}" \
        >"${WORK}/index.log" 2>&1 &
    INDEX_PID=$!
    INDEX_URL="https://${name}:${INDEX_PORT}/simple/"
    # Probe from a container first: an index a build container cannot reach
    # would otherwise surface as a refusal of the pin.
    local tries=0
    until "${RUNTIME}" run --rm -v "${INDEX_CA}:/lane-ca.crt:ro" "${PROBE_IMAGE}" python -c \
        "import ssl,sys,urllib.request; urllib.request.urlopen(sys.argv[1], timeout=10, context=ssl.create_default_context(cafile='/lane-ca.crt')).read()" \
        "${INDEX_URL}${PROBE_DIST}/" >/dev/null 2>&1; do
        tries=$((tries + 1))
        [[ ${tries} -lt 10 ]] || {
            cat "${WORK}/index.log" >&2
            fatal "the lane index at ${INDEX_URL} is not reachable from a container"
        }
        sleep 2
    done
    echo "lane index at ${INDEX_URL} (reachable from a container)"
}

# Name the lane index as the deployment's site package index (images.pip_index_url)
# under its CA (images.site_ca), or drop both. Config, not the environment: a PIP_INDEX_URL exported to `osprey
# build` would also steer the host's own pip, which reaches the index at
# another address than a build container does.
site_index() {
    host_py "${DEPLOY}/profile.yml" "$1" "${2:-}" <<'PY'
import sys
import yaml
path, url = sys.argv[1], sys.argv[2]
profile = yaml.safe_load(open(path, encoding="utf-8"))
config = profile.setdefault("config", {})
ca = sys.argv[3] if len(sys.argv) > 3 else ""
for key, value in (("images.pip_index_url", url), ("images.site_ca", ca)):
    if value:
        config[key] = value
    else:
        config.pop(key, None)
open(path, "w", encoding="utf-8").write(yaml.safe_dump(profile, sort_keys=False))
print(f"OK: site package index {url or '(none)'}")
PY
}

# Rewrite the machine's declaration with one extra requirement pin, commit it.
declare_pin() {
    cp "${WORKTREE_ROOT}/tests/fixtures/engine_machine/simulation/engines.yaml" \
        "${MACHINE}/facility/simulation/engines.yaml"
    {
        echo "  - path: engines/full_hook"
        [[ -z "$1" ]] || echo "  - requirement: \"$1\""
    } >>"${MACHINE}/facility/simulation/engines.yaml"
    commit_machine "declare ${1:-the fixture engines}"
}

# ===========================================================================
scaffold
echo "== scaffolded ${DEPLOY} (runtime ${RUNTIME})"

# -- 1. build ----------------------------------------------------------------
if wants build || wants rebuild || wants serve || wants parity || wants matrix || wants bundled; then
    build_dev "${WORK}/build1.log" || { tail -80 "${WORK}/build1.log" >&2; fatal "osprey build --dev failed"; }
    RENDER="$(render_root)"
    ENGINE_REF="$(record_field image_digest_tag)"
    SERVED_REF="$(record_field image)"
    host_py "${RENDER}/engine-packages.json" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
engines = record["engines"]
for name in ("linac", "full_hook"):
    if name not in engines:
        raise SystemExit(f"FATAL: the engine record names no {name!r}: {engines}")
print(f"OK: the engine record names {sorted(engines)} in {record['image']}")
PY
    FIRST_LAYERS="$(image_layers "${ENGINE_REF}")"
    echo "== 1 build: engine image ${ENGINE_REF}"
fi

# -- 2. a second build recompiles nothing ------------------------------------
if wants rebuild; then
    cp "${RENDER}/engine-packages.json" "${WORK}/record1.json"
    build_dev "${WORK}/build2.log" || { tail -80 "${WORK}/build2.log" >&2; fatal "the second osprey build failed"; }
    SPOOL="$(latest_engine_spool)"
    [[ -n "${SPOOL}" ]] || fatal "the second build spooled no engine-image build output"
    grep -Eq "^#[0-9]+ [0-9.]+ Building engine package" "${SPOOL}" &&
        fatal "the second build compiled an engine package again (see ${SPOOL})"
    grep -Eq "^#[0-9]+ [0-9.]+ Installing the declared engine packages" "${SPOOL}" &&
        fatal "the second build reinstalled the engine packages (see ${SPOOL})"
    [[ "$(image_layers "$(record_field image_digest_tag)")" == "${FIRST_LAYERS}" ]] ||
        fatal "the second build wrote new engine image layers: something recompiled"
    cmp -s "${WORK}/record1.json" "$(render_root)/engine-packages.json" ||
        fatal "the second build recorded another engine image"
    echo "== 2 rebuild: same engine image layers, nothing recompiled"
fi

# -- 3. serve ----------------------------------------------------------------
if wants serve || wants matrix || wants bundled; then
    osprey_in_deploy "${WORK}/up.log" up -d --dev || { tail -80 "${WORK}/up.log" >&2; fatal "osprey up -d --dev failed"; }
    ca_readback_moves
    echo "== 3 serve: the VA serves the fixture model"
fi

# -- 4. full-hook parity: in the image vs in process -------------------------
if wants parity; then
    PARITY="${WORK}/parity"
    rm -rf "${PARITY}"
    mkdir -p "${PARITY}"
    host_py "${PARITY}" "${WORKTREE_ROOT}/tests/fixtures/engines/full_hook" <<'PY'
import copy, json, sys, tomllib
from pathlib import Path
from osprey import repo_layout
from osprey.apps.sdk.testing import write_tree
from tests.facility.test_engine_route_parity import parity_tree
from osprey_connectors.simulation.engines import ENGINE_GROUP

out, package = Path(sys.argv[1]), Path(sys.argv[2])
write_tree(out / "tree" / repo_layout.entry("facility").path, copy.deepcopy(parity_tree()))
# The engine installed in process: its module and a dist-info with its entry point.
site = out / "site"
import shutil
shutil.copytree(package / "src" / "full_hook_engine", site / "full_hook_engine")
project = tomllib.loads((package / "pyproject.toml").read_text())["project"]
info = site / f"full_hook_engine-{project['version']}.dist-info"
info.mkdir()
(info / "METADATA").write_text(
    f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {project['version']}\n")
lines = [f"[{ENGINE_GROUP}]"] + [f"{k} = {v}" for k, v in project["entry-points"][ENGINE_GROUP].items()]
(info / "entry_points.txt").write_text("\n".join(lines) + "\n")
print("OK: parity tree and in-process site written")
PY
    # One payload, two legs: `in-process` puts the engine on the path; `image`
    # leaves it off and binds a route to the engine image.
    PARITY_LEG=$(cat <<'PY'
import json, sys
from pathlib import Path
from osprey import repo_layout

leg, out, image = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
facility_dir = out / "tree" / repo_layout.entry("facility").path
if leg == "in-process":
    sys.path.insert(0, str(out / "site"))
import importlib.metadata
from osprey_facility.build import build_facility
from osprey.facility.views.outputs import render_facility_outputs
from tests._builds import FRAMEWORK_CHECKS
from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

def build_and_render(render_dir):
    document = build_facility(facility_dir, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    render_dir.mkdir(parents=True)
    render_facility_outputs(render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir,
                            omitted_reported=set(), views_written={})

render_dir = out / leg
if leg == "in-process":
    build_and_render(render_dir)
else:
    try:
        importlib.import_module("full_hook_engine")
        raise SystemExit("FATAL: full_hook_engine is importable on the host; the routed leg proves nothing")
    except ModuleNotFoundError:
        pass
    from osprey.deployment.engine_image import EngineImage, read_inventory
    from osprey_connectors.simulation.engine_runtime import EngineRoute, engine_route
    import os
    runtime = os.environ["LANE_RUNTIME"]
    inventory = read_inventory(image, platform=None, runtime=runtime)
    if "full_hook" not in inventory.engines:
        raise SystemExit(f"FATAL: {image} does not carry full_hook")
    root = facility_dir.resolve()

    def launcher(route):
        argv = [runtime, "run", "--rm", "-i", "--network", "none"]
        for mount in route.mounts:
            argv += ["-v", f"{mount}:{mount}:ro"]
        return argv + [route.image, "python", "-m", "osprey_connectors.simulation._engine_host", "--serve"]

    route = EngineRoute(key=f"{image}@lane-parity", image=image, inventory=inventory,
                        declared={"full_hook": "full-hook-engine"},
                        declared_packages=("./engines/full_hook",), mounts=(root,),
                        launcher=launcher)
    with engine_route(route):
        build_and_render(render_dir)
files = sorted(p.relative_to(render_dir).as_posix() for p in render_dir.rglob("*") if p.is_file())
print(f"OK: {leg} leg rendered {len(files)} files")
PY
)
    host_py in-process "${PARITY}" "${SERVED_REF}" <<<"${PARITY_LEG}"
    LANE_RUNTIME="${RUNTIME}" host_py image "${PARITY}" "${SERVED_REF}" <<<"${PARITY_LEG}"
    host_py "${PARITY}" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
def files(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}
a, b = files(out / "in-process"), files(out / "image")
if not a or "facility.json" not in {Path(k).name for k in a}:
    raise SystemExit(f"FATAL: the in-process leg rendered no facility file: {sorted(a)}")
if a.keys() != b.keys():
    raise SystemExit(f"FATAL: the legs rendered different files: {sorted(a.keys() ^ b.keys())}")
differ = sorted(k for k in a if a[k] != b[k])
if differ:
    raise SystemExit(f"FATAL: these files differ between the image and in process: {differ}")
print(f"OK: {len(a)} facility and view files are the same bytes in the image and in process")
PY
    echo "== 4 parity: the full-hook engine renders the same in the image"
fi

# -- 5. model_response_matrix via the host SDK and the executor --------------
if wants matrix; then
    OSPREY_CONFIG="${RENDER}/config.yml" host_py "${RENDER}" <<'PY'
import asyncio, json, math, sys
from pathlib import Path
from osprey.apps.sdk import model_response_matrix
from osprey.mcp_server.python_executor.tools import model_response_matrix as tool_module

render = Path(sys.argv[1])
# SR runs on the full-hook engine, which only the engine image carries.
sdk = model_response_matrix("SR", render_root=render, timeout_s=300)
if sdk.unsolved or len(sdk.columns) != 2 or not sdk.rows:
    raise SystemExit(f"FATAL: the SDK answered {sdk.rows} x {sdk.columns}, unsolved {sdk.unsolved}")
flat = [v for row in sdk.matrix for v in row]
if not all(math.isfinite(v) for v in flat) or not any(abs(v) > 0 for v in flat):
    raise SystemExit(f"FATAL: the SDK matrix is degenerate: {sdk.matrix}")
tool = getattr(tool_module.model_response_matrix, "fn", tool_module.model_response_matrix)
answer = json.loads(asyncio.run(tool(model="SR")))
if answer["matrix"] != sdk.matrix:
    raise SystemExit(f"FATAL: the executor answered {answer['matrix']}, the SDK {sdk.matrix}")
print(f"OK: model_response_matrix answered {len(sdk.rows)}x{len(sdk.columns)} via SDK and executor")
PY
    echo "== 5 matrix: answered by model_solver through the SDK and the executor"
fi

# -- 6. a bundled-only image is refused --------------------------------------
if wants bundled; then
    # The context directory's name is the service it stages for: the VA's.
    BUNDLED_CTX="${WORK}/bundled/virtual_accelerator"
    rm -rf "${BUNDLED_CTX}"
    BUNDLED_ARGS="$(host_py "${DEPLOY}" "${PROJECT}" "${BUNDLED_CTX}" <<'PY'
import sys
from pathlib import Path
from osprey.cli.build_profile_load import load_profile
from osprey.cli.build_profile_presets import bundled_services_dir
from osprey.deployment.compose_generator import VA_CONTEXT_NAME, stage_va_image_context
from osprey.deployment.engine_image import va_image_identity, va_image_identity_for_context

repo, project, ctx = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
identity = va_image_identity(load_profile(repo / "profile.yml"), project)
stage_va_image_context(identity, ctx, dev_mode=True, declaration=None,
                       source_dir=str(bundled_services_dir() / VA_CONTEXT_NAME))
for name, value in va_image_identity_for_context(identity, ctx).build_args.items():
    print(f"ARG {name}={value}")
print("OK: bundled-only context staged")
PY
)" || fatal "staging the bundled-only context failed: ${BUNDLED_ARGS}"
    build_cmd=("${RUNTIME}" build -t "${BUNDLED_IMAGE}" -f "${BUNDLED_CTX}/Dockerfile")
    while IFS= read -r line; do
        [[ "${line}" == ARG\ * ]] && build_cmd+=(--build-arg "${line#ARG }")
    done <<<"${BUNDLED_ARGS}"
    "${build_cmd[@]}" "${BUNDLED_CTX}" >"${WORK}/bundled-build.log" 2>&1 ||
        { tail -60 "${WORK}/bundled-build.log" >&2; fatal "the bundled-only image did not build"; }
    osprey_in_deploy "${WORK}/down-bundled.log" down || true
    if OSPREY_VA_IMAGE="${BUNDLED_IMAGE}" osprey_in_deploy "${WORK}/up-bundled.log" up -d --dev; then
        fatal "osprey up accepted ${BUNDLED_IMAGE}, which carries no declared engine"
    fi
    grep -q "${BUNDLED_IMAGE} does not carry the engine" "${WORK}/up-bundled.log" ||
        { cat "${WORK}/up-bundled.log" >&2; fatal "the refusal does not name the image and the engines it lacks"; }
    echo "== 6 bundled: OSPREY_VA_IMAGE=<bundled-only> is refused"
fi
osprey_in_deploy "${WORK}/down.log" down || true

# -- 7. a pin that moves a carried distribution is refused -------------------
if wants carried; then
    [[ -n "${SERVED_REF:-}" ]] || fatal "the carried case needs the build case's image"
    CARRIED="$("${RUNTIME}" run --rm "${SERVED_REF}" python -c \
        'import importlib.metadata as m; print(m.version("numpy"))')"
    case "${CARRIED}" in
        1.26.4) MOVED="1.26.3" ;;
        *) MOVED="1.26.4" ;;
    esac
    declare_pin "numpy==${MOVED}"
    if build_dev "${WORK}/build-carried.log"; then
        fatal "a pin moving numpy ${CARRIED} -> ${MOVED} was accepted"
    fi
    # The refusal is read where `osprey build` points for it: its own output
    # and the full engine-image build output it names.
    cat "${WORK}/build-carried.log" "$(latest_engine_spool)" >"${WORK}/refusal-carried.log"
    grep -Eq "numpy==${MOVED}.*numpy==${CARRIED}|numpy==${CARRIED}.*numpy==${MOVED}|numpy ${CARRIED} -> ${MOVED}" \
        "${WORK}/refusal-carried.log" ||
        { tail -60 "${WORK}/build-carried.log" >&2; fatal "the refusal does not name both numpy ${CARRIED} and ${MOVED}"; }
    echo "== 7 carried: a pin moving numpy ${CARRIED} -> ${MOVED} is refused naming both"
fi

# -- 8. a pin younger than seven days is refused -----------------------------
if wants young || wants release; then
    start_index
fi
if wants young; then
    declare_pin "${PROBE_DIST}==1.0.0"
    site_index "${INDEX_URL}" "${INDEX_CA}"
    if build_dev "${WORK}/build-young.log"; then
        fatal "a pin uploaded today was accepted"
    fi
    cat "${WORK}/build-young.log" "$(latest_engine_spool)" >"${WORK}/refusal-young.log"
    grep -q "${PROBE_DIST}" "${WORK}/refusal-young.log" ||
        { tail -60 "${WORK}/build-young.log" >&2; fatal "the refusal does not name ${PROBE_DIST}"; }
    # The cause, not just words: the resolver says the cutoff filtered the
    # probe out (a fetch or trust failure says something else), and the
    # image's own refusal names the probe under the rule. The release case
    # below installs through the same index and CA, so the build trusts it.
    grep -Fq "\`${PROBE_DIST}\` was filtered by \`exclude-newer\`" "${WORK}/refusal-young.log" ||
        { tail -60 "${WORK}/build-young.log" >&2; fatal "the resolver did not refuse ${PROBE_DIST} for the upload-time cutoff"; }
    grep -Eq "ERROR: .*${PROBE_DIST}.*seven-day rule" "${WORK}/refusal-young.log" ||
        { tail -60 "${WORK}/build-young.log" >&2; fatal "the refusal of ${PROBE_DIST} does not name the seven-day rule"; }
    site_index ""
    echo "== 8 young: a pin uploaded today is refused naming the rule"
fi

# -- 9. the release path -----------------------------------------------------
if wants release; then
    declare_pin ""
    # The release the image pins: the identity's OSPREY_VERSION. The framework
    # wheel is built at exactly that version, so the pin resolves to this
    # checkout's code served from the lane index, and to nothing else.
    REL_VERSION="$(host_py "${DEPLOY}" "${PROJECT}" <<'PY' | sed -n 's/^VERSION //p'
import sys
from pathlib import Path
from osprey.cli.build_profile_load import load_profile
from osprey.deployment.engine_image import va_image_identity
identity = va_image_identity(load_profile(Path(sys.argv[1]) / "profile.yml"), sys.argv[2])
print("VERSION", identity.build_args["OSPREY_VERSION"])
print("OK: release version read")
PY
)"
    [[ -n "${REL_VERSION}" ]] || fatal "the image pins no OSPREY_VERSION"
    rm -f "${INDEX_DIR}"/old/*.whl
    (cd "${WORKTREE_ROOT}" &&
        uv build --all-packages --wheel -o "${INDEX_DIR}/old" &&
        rm -f "${INDEX_DIR}"/old/osprey_framework-*.whl &&
        SETUPTOOLS_SCM_PRETEND_VERSION="${REL_VERSION}" uv build --wheel -o "${INDEX_DIR}/old") \
        >"${WORK}/framework-wheels.log" 2>&1 &&
        ls "${INDEX_DIR}/old/osprey_framework-${REL_VERSION}-"*.whl >/dev/null 2>&1 ||
        { tail -40 "${WORK}/framework-wheels.log" >&2; fatal "the framework wheels did not build"; }
    rm -f "${DEPLOY}/uv.lock"
    site_index "${INDEX_URL}" "${INDEX_CA}"
    # This checkout is no tagged release, so `up` is told which release the
    # images pin: the one the lane index serves.
    export OSPREY_PIP_SPEC="osprey-framework==${REL_VERSION}"
    osprey_in_deploy "${WORK}/build-release.log" build --repo "${DEPLOY}" --skip-deps --skip-lifecycle ||
        { tail -80 "${WORK}/build-release.log" >&2; fatal "the release-path build failed"; }
    osprey_in_deploy "${WORK}/up-release.log" up -d ||
        { tail -80 "${WORK}/up-release.log" >&2; fatal "osprey up (release path) failed"; }
    ca_readback_moves
    osprey_in_deploy "${WORK}/down-release.log" down || true
    echo "== 9 release: the release-path image installs and serves the fixture"
fi

echo "PASS: engine-package lane (${CASES})"
