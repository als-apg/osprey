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
#  10. pyorbit: a second machine, tests/fixtures/pyorbit_machine, declares
#      PyORBIT3 as a source directory (fetched at the commit the package test
#      image pins, checked against its sha256, made a git repository of its
#      own at the release tag, as a submodule would be) and the pyorbit engine
#      as a wheel built from packages/osprey-pyorbit. Beside the fixture's
#      synthetic line it serves two more models on the vendored reference
#      deck, copied in at lane time only, each on the engine's default serving
#      profile: GATE_A on the Gate-A path, and GATE_B on the full Gate-B path
#      (D1) with its field-map cavities and their vendored field maps. The
#      case asserts:
#      a. the build compiles PyORBIT3 at the tag's version and records the
#         pyorbit engine (the version comes from the nested repository, so a
#         describe that answered from the machine's own tag fails), and the
#         built image already holds root's matplotlib font list: a throwaway
#         container looks for the file before anything imports the font
#         manager, which would build it and make the check vacuous;
#      first write: the first CA write after `up`, to GATE_A's most upstream
#         writable element, is timed to the republish of its last BPM and
#         reported against the 5 s criterion, never failed. It is the write
#         that pays any one-off cost a fresh container defers to its first
#         request, which the warm timings of d no longer see;
#      b. a corrector write moves a downstream BPM reading in the served VA,
#         and a cavity-phase write moves a downstream BPM phase, readings taken
#         before each write;
#      c. an unknown element and a refused response kind stop with the same
#         lines in the engine image as in process; the routed leg must reach
#         the engine as a RemoteEngine, since the host has the engine
#         installed and an in-process answer would compare it with itself;
#      d. for GATE_A and for GATE_B, the time from one write to the path's
#         most upstream writable element to the republish of its last BPM is
#         reported with the element, the host architecture and the 5 s
#         criterion it is held to. A number over the criterion is reported
#         for a ruling; it never fails the lane (the bands win over time).
#      e. the same machine with a stored archive: the profile deploys the
#         archiver store and recorder, and `osprey up` seeds the store's base
#         history. The seed holds every physics readback at what its model
#         solves, and the pyorbit engine is installed in the engine image
#         alone, so a seed that solved in the host's Python stops the start.
#         The store is read back from the host: its seed manifest is there, a
#         BPM position has samples older than this run, and every one of them
#         is a number, which a model that never solved cannot have written.
#      f. `osprey sim apply` of a scenario that steps that BPM position an
#         hour before the apply rewrites the event window of the stored
#         archive. The rewrite reads the same model, so it too runs in the
#         engine image: the seeded samples inside the window hold the stepped
#         value, and the ones before it are as the seed left them.
#      g. with the deployment down, the plot that scenario's session history
#         declares is rendered from the built project alone. It needs the
#         engine image and the render and nothing running: the plotted
#         samples are numbers the model solved, the stepped value among them.
#  11. dt4acc: a third machine, tests/fixtures/dt4acc_machine, declares the
#      dt4acc engine as a wheel built from packages/osprey-dt4acc and the
#      dt4acc-lib pre-release it is tested with as one exact pin, beside it.
#      Its one model is a small 6D ring; the lane adds the ring's measurement
#      file, so the response has a step. The case asserts:
#      a. the build installs the wheel and the pin and records the dt4acc
#         engine, and no distribution the image carries moved: the image's
#         own record lists dt4acc-lib and the engine among what the
#         declaration installed and pyAT not among them, and pyAT is the
#         version the checkout's lock holds. (The install is held to the
#         carried versions and its second freeze fails the build on any
#         move; the record is what that check wrote.)
#      b. served, with reading motion stilled (the machine declares no
#         texture and no noise, and the monitors must hold still for a
#         window before the write), one corrector write over EPICS of the
#         response matrix's own step moves every monitor by the matrix
#         column's prediction, within 1 % of the column's largest entry. The
#         matrix is fetched through the host SDK, so the deployment's
#         model_solver solves it: the host has no dt4acc-lib. A model that
#         never ran fails, since the column is not all zero.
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
#                            carried young release pyorbit dt4acc)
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
CASES="${ENGINE_LANE_CASES:-build rebuild serve parity matrix bundled carried young release pyorbit dt4acc}"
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

# The project's own volumes, by its compose label: the stored archive's data.
# A store keeps the password its volume was initialized with, and every
# scaffold writes a new one, so a volume an earlier run left refuses the start.
drop_volumes() {
    "${RUNTIME}" volume ls -q --filter "label=com.docker.compose.project=${PROJECT}" 2>/dev/null |
        xargs "${RUNTIME}" volume rm -f >/dev/null 2>&1 || true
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
    drop_volumes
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

# osprey in the deployment, its whole output kept in $1 (a log path), its time printed.
osprey_in_deploy() {
    local log="$1"
    shift
    local started=${SECONDS}
    set +e
    (cd "${DEPLOY}" && "${OSPREY_BIN}" "$@") >"${log}" 2>&1
    local rc=$?
    set -e
    echo "-- $(basename "${log}" .log): osprey $1 took $((SECONDS - started)) s"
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
    write_deployment
}

# The deployment around the machine: its profile and placeholder keys.
write_deployment() {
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
  control_system.connector.virtual_accelerator.serving: container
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

# Deploy the stored archive: the archiver store and its recorder, read through
# the MongoDB archiver, in place of the archive the lane otherwise never stands up.
stored_archive() {
    host_py "${DEPLOY}/profile.yml" <<'PY'
import sys
import yaml
path = sys.argv[1]
profile = yaml.safe_load(open(path, encoding="utf-8"))
profile["va_archiver"] = {"host": "localhost"}
config = profile.setdefault("config", {})
config.pop("archiver.settings.url", None)
config["archiver.type"] = "mongodb_archiver"
open(path, "w", encoding="utf-8").write(yaml.safe_dump(profile, sort_keys=False))
print("OK: the deployment stands up the stored archive")
PY
}

# A scenario of the machine that steps one channel's archived value: $1 is the
# scenario, $2 the channel, $3 the value it holds from an hour before the apply.
# Its session history holds one past session, which plotted that channel.
archive_step_scenario() {
    mkdir -p "${MACHINE}/facility/simulation/scenarios"
    cat >"${MACHINE}/facility/simulation/scenarios/$1.yaml" <<YAML
description: The archived $2 holds $3 from one hour before the set is applied.
archiver:
- channel: $2
  events:
  - shape: step
    at_offset: -3600
    to: $3
sessions:
- slug: step-review
  title: The step in $2
  when:
    days_ago: 1
    time: '12:00:00'
  parts:
  - title: The step in $2
    turns:
    - prompt: Plot $2 around the step.
      at_offset_s: 0
      channels:
      - $2
      steps:
      - tool:
          server: osprey_workspace
          name: create_interactive_plot
        input:
          title: $2 around the step
          code: save_artifact(fig, "$2 around the step")
        result: Saved the interactive plot.
      - answer: The plot is in the gallery.
      artifacts:
      - slug: step-plot
        form: plot
        title: $2 around the step
        source: $1/plots/step-plot.json
YAML
    commit_machine "the $1 scenario"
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

# ---------------------------------------------------------------------------
# The pyorbit machine: tests/fixtures/pyorbit_machine, with PyORBIT3 fetched
# into it as a repository of its own and the engine wheel built beside it,
# plus the GATE_A and GATE_B models on the vendored reference deck.
# ---------------------------------------------------------------------------
PYORBIT_FIXTURE="${WORKTREE_ROOT}/tests/fixtures/pyorbit_machine"
PYORBIT_IMAGE_FILE="${WORKTREE_ROOT}/packages/osprey-pyorbit/tests/image/Containerfile"
REFERENCE_DIR="${WORKTREE_ROOT}/tests/fixtures/openxal_linac"
ACCEPTANCE_DIR="${WORKTREE_ROOT}/tests/engines/pyorbit_acceptance"
# What the fixture's engines.yaml names: the wheel is built at this version.
PYORBIT_ENGINE_VERSION="0.0.0"

# A PyORBIT3 pin, read from the package test image: one source for the commit,
# its archive's sha256 and the tag the commit carries.
pyorbit_pin() {
    local value
    value="$(sed -n "s/^ARG $1=//p" "${PYORBIT_IMAGE_FILE}")"
    [[ -n "${value}" ]] || fatal "${PYORBIT_IMAGE_FILE} pins no $1"
    printf '%s' "${value}"
}

# PyORBIT3 at the pinned commit, into $1, as a git repository tagged with the
# release: the build reads its version from that repository's own describe.
fetch_pyorbit3() {
    local into="$1" commit sha tag archive
    commit="$(pyorbit_pin PYORBIT_COMMIT)"
    sha="$(pyorbit_pin PYORBIT_SHA256)"
    tag="$(pyorbit_pin PYORBIT_VERSION)"
    archive="${WORK}/pyorbit3-${commit}.tar.gz"
    if [[ ! -f "${archive}" ]]; then
        # --retry alone retries neither a failed connect nor an HTTP error
        # body, so one dropped connection to github.com would end the lane;
        # --retry-all-errors spends the budget on those too.
        curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors --connect-timeout 20 \
            -o "${archive}.part" \
            "https://github.com/PyORBIT-Collaboration/PyORBIT3/archive/${commit}.tar.gz" ||
            fatal "PyORBIT3 ${commit} could not be fetched"
        mv "${archive}.part" "${archive}"
    fi
    "${VENV_PY}" - "${archive}" "${sha}" <<'PY' || { rm -f "${archive}"; fatal "the PyORBIT3 archive does not match its pinned sha256"; }
import hashlib, sys
got = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
raise SystemExit(0 if got == sys.argv[2] else f"sha256 {got}, pinned {sys.argv[2]}")
PY
    rm -rf "${WORK}/pyorbit3-src" "${into}"
    mkdir -p "${WORK}/pyorbit3-src" "$(dirname "${into}")"
    tar -xzf "${archive}" -C "${WORK}/pyorbit3-src"
    mv "${WORK}/pyorbit3-src/PyORBIT3-${commit}" "${into}"
    git -C "${into}" init -q
    git -C "${into}" add -A
    git -C "${into}" -c user.email=lane@example.com -c user.name=lane commit -qm "PyORBIT3 ${commit}"
    git -C "${into}" tag "${tag}"
    PYORBIT_TAG="${tag}"
}

# GATE_<gate>: the reference deck's Gate-<gate> path ($1 is A or B) on the
# default serving profile (no fidelity key stated), one setpoint on the path's
# most upstream writable element and the path's last BPM. Gate B's path holds
# field-map cavities: their vendored field maps are copied beside the deck and
# listed. The deck and every name in it stay out of the committed fixture:
# they are written here, into the scaffolded machine.
add_gate_model() {
    host_py "${MACHINE}/facility" "${REFERENCE_DIR}" "${ACCEPTANCE_DIR}" \
        "${WORK}/gate_$(printf '%s' "$1" | tr 'AB' 'ab').json" "$1" <<'PY'
import json, shutil, sys
from pathlib import Path
import yaml

facility, reference, acceptance, spec_out = (Path(a) for a in sys.argv[1:5])
gate = sys.argv[5]
sys.path.insert(0, str(acceptance))
from conftest import read_probe
from test_fixture_data import GATE_A_PATH, GATE_B_PATH
from osprey_pyorbit.deck import BPM, FIELD_MAP, HCORRECTOR, QUADRUPOLE, VCORRECTOR, read_deck

DECK = "simulation/decks/reference.xdxf"
deck_file = facility / DECK
if not deck_file.is_file():
    shutil.copyfile(reference / "main.xdxf", deck_file)
raw = {"A": GATE_A_PATH, "B": GATE_B_PATH}[gate]
path = raw if isinstance(raw, str) else list(raw)
deck = read_deck(deck_file)
elements = deck.resolve_path(path)

field_maps = {}
for cavity in deck.cavities_on(path):
    if cavity.kind == FIELD_MAP and cavity.field_map_file:
        name = cavity.field_map_file
        field_maps[name] = f"{name}.edz"
        target = deck_file.parent / field_maps[name]
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reference / field_maps[name], target)
if gate == "B" and not field_maps:
    raise SystemExit(f"FATAL: the Gate-B path {path} holds no field-map cavity")

def writable(e):
    # The element a record names, its engine block, and a step that moves the beam.
    if e.kind in (HCORRECTOR, VCORRECTOR):
        return e.id, {"attribute": "field", "axis": "x" if e.kind == HCORRECTOR else "y"}, 1e-4
    if e.kind == QUADRUPOLE:
        return e.id, {"attribute": "field"}, 0.02 * abs(e.field or 0.0) or 0.1
    if e.cavity is not None:
        return e.cavity, {"attribute": "phase"}, 5.0
    return None

first = next((w for w in map(writable, elements) if w is not None), None)
bpms = [e for e in elements if e.kind == BPM]
if first is None or not bpms:
    raise SystemExit(f"FATAL: the Gate-{gate} path {path} has no writable element or no BPM")
element, block, step = first
last = bpms[-1].id
probe = read_probe(reference / "probe.0.xml")
beam = {"kinetic_energy_mev": probe.kinetic_energy_mev, "mass_mev": probe.mass_mev,
        "charge": probe.charge, "twiss": {p: dict(t) for p, t in probe.twiss.items()}}
prefix = f"G{gate}"
setpoint, readback = f"{prefix}:WRITE:SP", f"{prefix}:WRITE:RB"
monitors = [f"{prefix}:BPM:POSITION:X", f"{prefix}:BPM:POSITION:Y", f"{prefix}:BPM:PHASE"]
settings = {"solve": "single_pass", "path": path, "beam": beam}
if field_maps:
    settings["field_maps"] = field_maps
model = {
    "name": f"GATE_{gate}", "engine": "pyorbit", "deck": DECK,
    "settings": {"pyorbit": settings},
    "wiring": [
        {"inputs": [{"address": setpoint}], "reads": [{"address": readback}],
         "element": element, "engine": block},
        *({"reads": [{"address": a}], "element": last, "engine": {"axis": axis}}
          for a, axis in zip(monitors, ("x", "y", "phase"))),
    ],
}
# Every wired channel sits on a device: one for the written element, one for the BPM.
written, monitor = {"device": f"{prefix}/WRITE"}, {"device": f"{prefix}/BPM"}
devices = [{"id": written["device"]}, {"id": monitor["device"]}]
channels = [{"id": setpoint, "role": "setpoint", "pair": readback, "on": written},
            {"id": readback, "on": written}, *({"id": a, "on": monitor} for a in monitors)]
# Rows go through JSON first: a block shared by two records would dump as a
# YAML anchor, and each gate's appended anchors would collide in one file.
for rel, rows in (("simulation/models.yaml", [model]), ("records/channels.yaml", channels),
                  ("records/devices.yaml", devices)):
    with open(facility / rel, "a", encoding="utf-8") as f:
        f.write(yaml.safe_dump(json.loads(json.dumps(rows)), sort_keys=False))
spec = {"gate": gate, "element": element, "kind": block, "step": step, "sp": setpoint,
        "monitors": monitors, "last_bpm": last, "path": path,
        "elements": len(elements), "field_maps": sorted(field_maps)}
spec_out.write_text(json.dumps(spec), encoding="utf-8")
print(f"OK: GATE_{gate} writes {element} {block} by {step:g} and reads BPM {last} on {path}"
      f" ({len(elements)} elements, {len(field_maps)} field map(s))")
PY
}

scaffold_pyorbit() {
    rm -rf "${DEPLOY}"
    mkdir -p "${MACHINE}/facility" "${DEPLOY}/facility"
    cp -R "${PYORBIT_FIXTURE}/." "${MACHINE}/facility/"
    cat >"${MACHINE}/facility/identity.yaml" <<'YAML'
code: po
name: PyORBIT Lane Machine
description: A short linac on the declared PyORBIT3 engine, for the engine-package container lane.
YAML
    fetch_pyorbit3 "${MACHINE}/facility/engines/pyorbit3"
    (cd "${WORKTREE_ROOT}" &&
        SETUPTOOLS_SCM_PRETEND_VERSION="${PYORBIT_ENGINE_VERSION}" \
            uv build --package osprey-pyorbit --wheel -o "${MACHINE}/facility/wheels") \
        >"${WORK}/pyorbit-wheel.log" 2>&1 ||
        { tail -40 "${WORK}/pyorbit-wheel.log" >&2; fatal "the pyorbit engine wheel did not build"; }
    [[ -f "${MACHINE}/facility/wheels/osprey_pyorbit-${PYORBIT_ENGINE_VERSION}-py3-none-any.whl" ]] ||
        fatal "the engine wheel is not the one engines.yaml names: $(ls "${MACHINE}/facility/wheels")"
    add_gate_model A
    add_gate_model B
    git -C "${MACHINE}" init -q
    # PyORBIT3 enters the machine as a nested repository, the way a submodule does.
    commit_machine "the pyorbit machine"
    git -C "${MACHINE}" tag v1.0.0
    write_deployment
}

# Channel Access: write $2 += $3 and require one of the monitors after it to
# move. $4 is `phase` when the monitors are phases in degrees, compared
# wrapped, else `value`.
ca_write_moves() {
    EPICS_CA_NAME_SERVERS="localhost:${VA_CA_PORT}" EPICS_CA_AUTO_ADDR_LIST=NO \
        EPICS_CA_ADDR_LIST="" host_py "${BOOT_TIMEOUT_SECS}" "$@" <<'PY'
import asyncio, sys, time
import aioca

timeout, sp, step, compare = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4]
monitors = sys.argv[5:]

def moved(a, b):
    d = a - b
    return abs((d + 180.0) % 360.0 - 180.0) if compare == "phase" else abs(d)

async def main() -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            before = [float(v) for v in await aioca.caget(monitors, timeout=5)]
            value = float(await aioca.caget(sp, timeout=5))
            break
        except Exception as exc:  # the VA is still starting
            if time.monotonic() > deadline:
                raise SystemExit(f"FATAL: the VA never served {monitors}: {exc}")
            await asyncio.sleep(3)
    await aioca.caput(sp, value + step, wait=True, timeout=120)
    by = 0.0
    end = time.monotonic() + 120
    while time.monotonic() < end:
        after = [float(v) for v in await aioca.caget(monitors, timeout=5)]
        by = max(moved(a, b) for a, b in zip(after, before))
        if by > 1e-9:
            break
        await asyncio.sleep(1)
    if by <= 1e-9:
        raise SystemExit(f"FATAL: none of {monitors} moved after {sp} += {step:g}: {before}")
    print(f"OK: {monitors} moved by {by:g} after {sp} += {step:g} (from {value:g})")

asyncio.run(main())
PY
}

# The time from one write to GATE_<gate>'s setpoint ($1 is A or B) to the
# first changed reading of its last BPM, read from the host, held to the
# proposal's 5 s criterion. Reported, never a failure on the number. $2, when
# given, prefixes the reported label (`first-write` for the first CA write
# after `up`).
gate_timing() {
    EPICS_CA_NAME_SERVERS="localhost:${VA_CA_PORT}" EPICS_CA_AUTO_ADDR_LIST=NO \
        EPICS_CA_ADDR_LIST="" host_py "${BOOT_TIMEOUT_SECS}" \
        "${WORK}/gate_$(printf '%s' "$1" | tr 'AB' 'ab').json" "$(uname -m)" "${2:-}" <<'PY'
import asyncio, json, sys, time
import aioca

timeout, spec, arch = float(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
sp, monitors, step, gate = spec["sp"], spec["monitors"], spec["step"], spec["gate"]
label = " ".join(part for part in (sys.argv[4], f"gate-{gate}") if part)
CRITERION_S = 5.0
WAIT_S = 600.0

async def main() -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            before = {m: float(v) for m, v in zip(monitors, await aioca.caget(monitors, timeout=5))}
            value = float(await aioca.caget(sp, timeout=5))
            break
        except Exception as exc:  # the VA is still starting
            if time.monotonic() > deadline:
                raise SystemExit(f"FATAL: the VA never served GATE_{gate} {monitors}: {exc}")
            await asyncio.sleep(3)
    changed = asyncio.Event()
    seen = {}

    def update(reading, index):
        name = monitors[index]
        if name not in seen and float(reading) != before[name]:
            seen[name] = time.monotonic()
            changed.set()

    subscriptions = aioca.camonitor(monitors, update, notify_disconnect=False)
    # Each monitor's first callback is the current value. A reading that moves
    # with no write would be timed in place of the write, so it is reported.
    await asyncio.sleep(2)
    if seen:
        print(f"TIMING: {label} not measured: {sorted(seen)} moved with no write on {arch} "
              "(reported, not failed)")
    else:
        start = time.monotonic()
        await aioca.caput(sp, value + step, wait=True, timeout=WAIT_S)
        put_s = time.monotonic() - start
        try:
            await asyncio.wait_for(changed.wait(), timeout=WAIT_S)
        except asyncio.TimeoutError:
            print(f"TIMING: {label} write to {spec['element']} -> no republish of BPM "
                  f"{spec['last_bpm']} within {WAIT_S:g} s on {arch} "
                  f"(over the {CRITERION_S:g} s criterion; reported, not failed)")
        else:
            first = min(seen.values()) - start
            verdict = (f"within the {CRITERION_S:g} s criterion" if first <= CRITERION_S
                       else f"over the {CRITERION_S:g} s criterion; reported for a ruling, not failed")
            print(f"TIMING: {label} write to {spec['element']} ({spec['kind']}) -> last BPM "
                  f"{spec['last_bpm']} republish {first:.2f} s on {arch}, {verdict} "
                  f"(caput returned after {put_s:.2f} s; default serving profile; "
                  f"path {spec['path']}, {spec['elements']} elements, "
                  f"{len(spec['field_maps'])} field map(s))")
    for subscription in subscriptions:
        subscription.close()
    print(f"OK: {label} timing reported")

asyncio.run(main())
PY
}

# ---------------------------------------------------------------------------
# The dt4acc machine: tests/fixtures/dt4acc_machine, with the engine wheel
# built beside it under the name its engines.yaml declares, and a measurement
# file stating the step the ring's response is solved at.
# ---------------------------------------------------------------------------
DT4ACC_FIXTURE="${WORKTREE_ROOT}/tests/fixtures/dt4acc_machine"
# What the fixture's engines.yaml names: the wheel is built at this version.
DT4ACC_ENGINE_VERSION="0.0.0"
# The corrector the response case writes, and the kick step (rad) its response
# is solved at. No record states a calibration, so the hardware step is this.
DT4ACC_CORRECTOR="RING:HCM01:KICK:SP"
DT4ACC_STEP="1.0e-05"

scaffold_dt4acc() {
    rm -rf "${DEPLOY}"
    mkdir -p "${MACHINE}/facility" "${DEPLOY}/facility"
    cp -R "${DT4ACC_FIXTURE}/." "${MACHINE}/facility/"
    cat >"${MACHINE}/facility/identity.yaml" <<'YAML'
code: dr
name: dt4acc Lane Machine
description: A small storage ring on the declared dt4acc engine, for the engine-package container lane.
YAML
    mkdir -p "${MACHINE}/facility/simulation/measurement"
    printf 'corrector_delta: %s\n' "${DT4ACC_STEP}" \
        >"${MACHINE}/facility/simulation/measurement/RING.yaml"
    (cd "${WORKTREE_ROOT}" &&
        SETUPTOOLS_SCM_PRETEND_VERSION="${DT4ACC_ENGINE_VERSION}" \
            uv build --package osprey-dt4acc --wheel -o "${MACHINE}/facility/wheels") \
        >"${WORK}/dt4acc-wheel.log" 2>&1 ||
        { tail -40 "${WORK}/dt4acc-wheel.log" >&2; fatal "the dt4acc engine wheel did not build"; }
    [[ -f "${MACHINE}/facility/wheels/osprey_dt4acc-${DT4ACC_ENGINE_VERSION}-py3-none-any.whl" ]] ||
        fatal "the engine wheel is not the one engines.yaml names: $(ls "${MACHINE}/facility/wheels")"
    git -C "${MACHINE}" init -q
    commit_machine "the dt4acc machine"
    git -C "${MACHINE}" tag v1.0.0
    write_deployment
}

# The dt4acc-lib version the fixture's engines.yaml pins: one source for it.
dt4acc_lib_pin() {
    local value
    value="$(sed -n 's/^ *- requirement: *dt4acc-lib==\([^ ]*\) *$/\1/p' \
        "${DT4ACC_FIXTURE}/simulation/engines.yaml")"
    [[ -n "${value}" ]] || fatal "${DT4ACC_FIXTURE}/simulation/engines.yaml pins no dt4acc-lib"
    printf '%s' "${value}"
}

# The response of RING to $2, fetched through the host SDK from the render at
# $1, held against one CA write of the matrix's own step to $2: every monitor
# must move by the column's prediction within 1 % of its largest entry. The
# monitors must first hold still, so no reading motion is mistaken for the
# response.
dt4acc_response_moves() {
    OSPREY_CONFIG="$1/config.yml" EPICS_CA_NAME_SERVERS="localhost:${VA_CA_PORT}" \
        EPICS_CA_AUTO_ADDR_LIST=NO EPICS_CA_ADDR_LIST="" \
        host_py "$1" "$2" "${MACHINE}/facility/simulation/models.yaml" "${BOOT_TIMEOUT_SECS}" \
        "${DT4ACC_STEP}" <<'PY'
import asyncio, math, sys, time
from pathlib import Path
import aioca
import yaml
from osprey.apps.sdk import model_response_matrix
from osprey.simulation.model_request import resolve_model_request

render, sp, models_file = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
timeout, declared = float(sys.argv[4]), float(sys.argv[5])
MODEL = "RING"
TOLERANCE = 0.01
STILL_S = 5

model = next(m for m in yaml.safe_load(models_file.read_text(encoding="utf-8")) if m["name"] == MODEL)
monitors = sorted({e["address"] for r in model["wiring"] for e in r.get("reads") or []
                   if ":POSITION:" in e["address"]})
if not monitors:
    raise SystemExit(f"FATAL: {MODEL} wires no monitor")


def response() -> tuple[float, dict[str, float], float, float]:
    """The step, each monitor's predicted move, the 1 % band and the column's scale."""
    # The step the matrix is solved at, as the SDK resolves it: the measurement
    # file's corrector_delta in the corrector's hardware unit.
    step = resolve_model_request(MODEL, [sp], render_root=render).steps[sp]
    if not math.isclose(step, declared, rel_tol=1e-12):
        raise SystemExit(f"FATAL: the response step of {sp} resolved to {step}, not {declared}")
    sdk = model_response_matrix(MODEL, [sp], render_root=render, timeout_s=300)
    if sdk.unsolved or sdk.columns != [sp]:
        raise SystemExit(f"FATAL: the SDK solved columns {sdk.columns}, unsolved {sdk.unsolved}")
    if sorted(sdk.rows) != monitors:
        raise SystemExit(f"FATAL: the matrix rows {sdk.rows} are not the wired monitors {monitors}")
    column = {row: values[0] for row, values in zip(sdk.rows, sdk.matrix)}
    scale = max(abs(v) for v in column.values())
    if not all(math.isfinite(v) for v in column.values()) or scale == 0.0:
        raise SystemExit(f"FATAL: the column of {sp} is degenerate: {column}")
    predicted = {m: column[m] * step for m in monitors}
    return step, predicted, TOLERANCE * scale * abs(step), scale


async def read() -> list[float]:
    return [float(v) for v in await aioca.caget(monitors, timeout=5)]


async def main() -> None:
    deadline = time.monotonic() + timeout
    # Served, solved and still: the same readings STILL_S seconds in a row, not
    # all zero (the ring's 6D closed orbit is not, so all-zero readings are a
    # model that has not published a solve yet).
    before, held = None, 0
    while held < STILL_S:
        try:
            now = await read()
        except Exception as exc:  # the VA is still starting
            if time.monotonic() > deadline:
                raise SystemExit(f"FATAL: the VA never served {monitors}: {exc}")
            await asyncio.sleep(3)
            continue
        held = held + 1 if now == before and any(v != 0.0 for v in now) else 0
        before = now
        if time.monotonic() > deadline:
            raise SystemExit(f"FATAL: the monitors never held still, solved, for {STILL_S} s: {now}")
        await asyncio.sleep(1)
    # Fetched once the deployment serves: its model_solver answers for the host.
    step, predicted, band, scale = response()
    value = float(await aioca.caget(sp, timeout=5))
    await aioca.caput(sp, value + step, wait=True, timeout=120)
    end = time.monotonic() + 120
    while True:
        after = dict(zip(monitors, await read()))
        off = {m: abs(after[m] - b - predicted[m]) for m, b in zip(monitors, before)}
        worst = max(off, key=off.get)
        if off[worst] <= band:
            break
        if time.monotonic() > end:
            raise SystemExit(
                f"FATAL: after {sp} += {step:g}, {worst} moved by {after[worst] - before[monitors.index(worst)]:.6g},"
                f" the matrix predicts {predicted[worst]:.6g}; off by {off[worst]:.3g}, the 1 % band is {band:.3g}"
            )
        await asyncio.sleep(1)
    print(
        f"OK: {len(monitors)} monitors moved by the {sp} column after += {step:g}, worst {worst} "
        f"off by {off[worst]:.3g} (band {band:.3g}, 1 % of the column's largest entry {scale:.6g})"
    )


asyncio.run(main())
PY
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
stage_va_image_context(ctx, dev_mode=True, declaration=None,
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
    # images pin: the one the lane index serves. Set per command, never exported: the
    # project image takes it as a build arg, so a later case that saw it would build that
    # image cold.
    REL_SPEC="osprey-framework==${REL_VERSION}"
    OSPREY_PIP_SPEC="${REL_SPEC}" osprey_in_deploy "${WORK}/build-release.log" build --repo "${DEPLOY}" --skip-deps --skip-lifecycle ||
        { tail -80 "${WORK}/build-release.log" >&2; fatal "the release-path build failed"; }
    OSPREY_PIP_SPEC="${REL_SPEC}" osprey_in_deploy "${WORK}/up-release.log" up -d ||
        { tail -80 "${WORK}/up-release.log" >&2; fatal "osprey up (release path) failed"; }
    ca_readback_moves
    osprey_in_deploy "${WORK}/down-release.log" down || true
    echo "== 9 release: the release-path image installs and serves the fixture"
fi

# -- 10. pyorbit: PyORBIT3 by path, the engine by wheel ----------------------
if wants pyorbit; then
    osprey_in_deploy "${WORK}/down-before-pyorbit.log" down || true
    scaffold_pyorbit
    echo "== 10 pyorbit: scaffolded ${DEPLOY} with PyORBIT3 ${PYORBIT_TAG}"
    build_dev "${WORK}/build-pyorbit.log" ||
        { tail -80 "${WORK}/build-pyorbit.log" >&2; fatal "osprey build --dev of the pyorbit machine failed"; }
    grep -Eq "^#[0-9]+ [0-9.]+ Building engine package .*pyorbit3 at ${PYORBIT_TAG//./\\.}\$" "$(latest_engine_spool)" ||
        fatal "the build did not compile PyORBIT3 at ${PYORBIT_TAG} (see $(latest_engine_spool))"
    host_py "$(render_root)/engine-packages.json" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
if "pyorbit" not in record["engines"]:
    raise SystemExit(f"FATAL: the engine record names no 'pyorbit': {record['engines']}")
print(f"OK: the engine record names {sorted(record['engines'])} in {record['image']}")
PY
    PYORBIT_REF="$(record_field image)"
    # The font list is looked for before the font manager is imported: that
    # import builds a missing list, so it only names the file looked for.
    FONT_CACHE="$("${RUNTIME}" run --rm "${PYORBIT_REF}" python -c '
import glob, os, matplotlib
cachedir = matplotlib.get_cachedir()
present = sorted(glob.glob(os.path.join(cachedir, "fontlist-v*.json")))
from matplotlib.font_manager import FontManager
expected = os.path.join(cachedir, f"fontlist-v{FontManager.__version__}.json")
if expected not in present or os.path.getsize(expected) == 0:
    raise SystemExit(f"FATAL: the image holds no font list {expected}; found {present}")
print(f"OK: {expected}")
')" || fatal "the image ${PYORBIT_REF} builds its matplotlib font list at run time"
    [[ "${FONT_CACHE}" == "OK: /root/"* ]] ||
        fatal "the image's font list is not root's: ${FONT_CACHE}"
    echo "== 10a pyorbit: built ${PYORBIT_REF}, holding ${FONT_CACHE#OK: }"

    osprey_in_deploy "${WORK}/up-pyorbit.log" up -d --dev ||
        { tail -80 "${WORK}/up-pyorbit.log" >&2; fatal "osprey up -d --dev of the pyorbit machine failed"; }
    # Before any other write: the first CA write after `up`, on a deck model.
    gate_timing A first-write | tee "${WORK}/first-write-timing.log"
    grep -q '^TIMING: first-write gate-A ' "${WORK}/first-write-timing.log" ||
        fatal "the first-write timing reported nothing"
    ca_write_moves LN:HC1:FIELD:SP 1e-3 value \
        LN:BPM1:POSITION:X LN:BPM2:POSITION:X LN:BPM3:POSITION:X
    ca_write_moves LN:CAV1:PHASE:SP 20 phase LN:BPM2:PHASE LN:BPM3:PHASE
    echo "== 10b pyorbit: a corrector write moves a downstream BPM, a cavity-phase write its phase"

    # Stop lines, in the image and in process, of the fixture with one BPM's
    # element renamed to one the deck lacks, and of a refused response kind.
    PYPARITY="${WORK}/pyorbit-parity"
    rm -rf "${PYPARITY}"
    host_py "${PYPARITY}" "${PYORBIT_FIXTURE}" <<'PY'
import shutil, sys
from pathlib import Path
import yaml
from osprey import repo_layout

out, fixture = Path(sys.argv[1]), Path(sys.argv[2])
facility = out / "tree" / repo_layout.entry("facility").path
shutil.copytree(fixture, facility, ignore=shutil.ignore_patterns("engines.yaml"))
models = yaml.safe_load((facility / "simulation/models.yaml").read_text(encoding="utf-8"))
for record in models[0]["wiring"]:
    if record.get("element") == "BPM3":
        record["element"] = "NOSUCH"
(facility / "simulation/models.yaml").write_text(yaml.safe_dump(models, sort_keys=False))
print(f"OK: unknown-element tree written under {facility}")
PY
    PYORBIT_LEG=$(cat <<'PY'
import json, os, sys
from pathlib import Path
import yaml
from osprey import repo_layout
from osprey_connectors.simulation.engine_proxy import RemoteEngine
from osprey_connectors.simulation.engine_runtime import EngineRoute, engine_route, lookup_engine
from osprey_facility.build import LATER_STAGES
from osprey_facility.validate import run_stages
from tests._builds import FRAMEWORK_CHECKS

leg, out, image = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
facility_dir = (out / "tree" / repo_layout.entry("facility").path).resolve()
SP = "LN:HC1:FIELD:SP"

def answers():
    plugin = lookup_engine("pyorbit")
    if (leg == "image") != isinstance(plugin, RemoteEngine):
        raise SystemExit(f"FATAL: the {leg} leg reached {plugin!r}")
    report = run_stages(facility_dir, project_name="demo", later=LATER_STAGES,
                        extra_checks=FRAMEWORK_CHECKS)
    stops = [e.format_message() for e in report.errors]
    model = yaml.safe_load((facility_dir / "simulation/models.yaml").read_text())[0]
    wiring = model["wiring"]
    try:
        plugin.response_matrix(str(facility_dir / model["deck"]), wiring, model["settings"],
                               [SP], {SP: 1e-4}, kind="trajectory")
    except Exception as exc:
        refused = [isinstance(exc, tuple(plugin.REFUSAL_ERRORS)), str(exc)]
    else:
        raise SystemExit("FATAL: a trajectory response was answered")
    return {"stops": stops, "refused": refused}

if leg == "in-process":
    found = answers()
else:
    from osprey.deployment.engine_image import read_inventory
    runtime = os.environ["LANE_RUNTIME"]
    inventory = read_inventory(image, platform=None, runtime=runtime)
    if "pyorbit" not in inventory.engines:
        raise SystemExit(f"FATAL: {image} does not carry pyorbit")

    def launcher(route):
        argv = [runtime, "run", "--rm", "-i", "--network", "none"]
        for mount in route.mounts:
            argv += ["-v", f"{mount}:{mount}:ro"]
        return argv + [route.image, "python", "-m", "osprey_connectors.simulation._engine_host", "--serve"]

    route = EngineRoute(key=f"{image}@lane-pyorbit-parity", image=image, inventory=inventory,
                        declared={"pyorbit": "osprey-pyorbit"},
                        declared_packages=("./engines/pyorbit3", "./wheels/osprey_pyorbit.whl"),
                        mounts=(facility_dir,), launcher=launcher)
    with engine_route(route):
        found = answers()
(out / f"{leg}.json").write_text(json.dumps(found, indent=1))
print(f"OK: {leg} leg: {len(found['stops'])} stop(s), refusal {found['refused'][1]!r}")
PY
)
    host_py in-process "${PYPARITY}" "${PYORBIT_REF}" <<<"${PYORBIT_LEG}"
    LANE_RUNTIME="${RUNTIME}" host_py image "${PYPARITY}" "${PYORBIT_REF}" <<<"${PYORBIT_LEG}"
    host_py "${PYPARITY}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
a, b = (json.loads((out / f"{leg}.json").read_text()) for leg in ("in-process", "image"))
if not any("NOSUCH" in line for line in a["stops"]):
    raise SystemExit(f"FATAL: no in-process stop names the unknown element: {a['stops']}")
if a["stops"] != b["stops"]:
    raise SystemExit(f"FATAL: the stop lines differ:\n in process {a['stops']}\n in image   {b['stops']}")
if not a["refused"][0] or "'trajectory'" not in a["refused"][1]:
    raise SystemExit(f"FATAL: the in-process refusal is not the engine's: {a['refused']}")
if a["refused"] != b["refused"]:
    raise SystemExit(f"FATAL: the refusals differ: in process {a['refused']}, in image {b['refused']}")
print(f"OK: {len(a['stops'])} stop line(s) and the kind refusal are the same in the image and in process")
PY
    echo "== 10c pyorbit: an unknown element and a refused kind stop the same in the image"

    for gate in A B; do
        gate_timing "${gate}" | tee "${WORK}/gate-${gate}-timing.log"
        grep -q "^TIMING: gate-${gate} " "${WORK}/gate-${gate}-timing.log" ||
            fatal "the gate-${gate} timing reported nothing"
    done
    osprey_in_deploy "${WORK}/down-pyorbit.log" down || true

    # The stored archive of a machine whose engine the host does not have.
    stored_archive
    archive_step_scenario bpm-offset LN:BPM1:POSITION:X 0.004
    drop_volumes
    build_dev "${WORK}/build-pyorbit-archive.log" ||
        { tail -80 "${WORK}/build-pyorbit-archive.log" >&2; fatal "osprey build --dev of the pyorbit machine with a stored archive failed"; }
    SEED_STARTED="$(date +%s)"
    osprey_in_deploy "${WORK}/up-pyorbit-archive.log" up -d --dev ||
        { tail -80 "${WORK}/up-pyorbit-archive.log" >&2; fatal "osprey up -d --dev did not seed the stored archive of the pyorbit machine"; }
    host_py "${DEPLOY}" "${SEED_STARTED}" LN:BPM1:POSITION:X <<'PY'
import math, sys
from datetime import UTC, datetime
from pathlib import Path
import yaml
from osprey.simulation.apply import archiver_collection, archiver_store_config
from osprey_connectors.archiver import field_name
from osprey_connectors.simulation.archive import DATE_FIELD, MANIFEST_ID

project, started, channel = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
config = yaml.safe_load((project / "build" / "config.yml").read_text(encoding="utf-8"))
store = archiver_store_config(config, project)
if store is None:
    raise SystemExit("FATAL: the render names no stored archive")
before = datetime.fromtimestamp(started, UTC)
with archiver_collection(store) as collection:
    if collection.find_one({"_id": MANIFEST_ID}) is None:
        raise SystemExit("FATAL: the store holds no seed manifest")
    field = field_name(channel)
    seeded = list(
        collection.find({DATE_FIELD: {"$lt": before}, field: {"$exists": True}}).limit(2000)
    )
if not seeded:
    raise SystemExit(f"FATAL: {channel} has no sample older than this run's `osprey up`")
values = [sample[field] for sample in seeded]
bad = [v for v in values if not isinstance(v, (int, float)) or not math.isfinite(v)]
if bad:
    raise SystemExit(f"FATAL: {len(bad)} of {len(values)} seeded {channel} samples are not numbers: {bad[:3]}")
print(f"OK: {len(values)} seeded samples of {channel}, all finite")
PY
    echo "== 10e pyorbit: osprey up seeded the stored archive from the engine image"

    osprey_in_deploy "${WORK}/sim-apply-pyorbit.log" sim apply bpm-offset --yes --no-seed-logbook ||
        { tail -80 "${WORK}/sim-apply-pyorbit.log" >&2; fatal "osprey sim apply did not rebuild the stored archive of the pyorbit machine"; }
    grep -Eq 'Archive rebuilt: [1-9][0-9,]* documents of generated history; rewrote [1-9]' "${WORK}/sim-apply-pyorbit.log" ||
        { cat "${WORK}/sim-apply-pyorbit.log" >&2; fatal "osprey sim apply reported no generated history or no rewritten event-window sample"; }
    host_py "${DEPLOY}" "${SEED_STARTED}" LN:BPM1:POSITION:X 0.004 <<'PY'
import sys
from datetime import UTC, datetime
from pathlib import Path
import yaml
from osprey.simulation.apply import archiver_collection, archiver_store_config
from osprey_connectors.archiver import field_name
from osprey_connectors.simulation.archive import DATE_FIELD

project, started, channel = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
stepped = float(sys.argv[4])
config = yaml.safe_load((project / "build" / "config.yml").read_text(encoding="utf-8"))
store = archiver_store_config(config, project)
if store is None:
    raise SystemExit("FATAL: the render names no stored archive")
field = field_name(channel)


def mean_between(collection, low, high):
    # The seeded samples from `low` to `high` seconds before this run's `osprey up`.
    window = {
        "$gte": datetime.fromtimestamp(started - low, UTC),
        "$lte": datetime.fromtimestamp(started - high, UTC),
    }
    values = [s[field] for s in collection.find({DATE_FIELD: window, field: {"$exists": True}})]
    if len(values) < 50:
        raise SystemExit(
            f"FATAL: only {len(values)} seeded {channel} samples {low}..{high} s before the start"
        )
    return sum(values) / len(values), len(values)


with archiver_collection(store) as collection:
    # The step sits an hour before the apply, which ran after the start: the half
    # hour before the start is inside its window, the hour before that is not.
    inside, inside_count = mean_between(collection, 1800, 60)
    before, before_count = mean_between(collection, 7200, 3700)
if abs(inside - stepped) > 0.0005:
    raise SystemExit(
        f"FATAL: {channel} averages {inside} inside the event window, not the stepped {stepped}"
    )
if abs(before - stepped) < 0.001:
    raise SystemExit(
        f"FATAL: {channel} averages {before} before the event window, where the seed has no step"
    )
print(
    f"OK: {inside_count} samples of {channel} hold the step ({inside:.6f}); "
    f"{before_count} before it do not ({before:.6f})"
)
PY
    echo "== 10f pyorbit: osprey sim apply rewrote the event window from the engine image"
    osprey_in_deploy "${WORK}/down-pyorbit-archive.log" down || true

    [[ -z "$("${RUNTIME}" ps -q --filter "label=com.docker.compose.project=${PROJECT}")" ]] ||
        fatal "containers of ${PROJECT} are still running after osprey down"
    host_py "${DEPLOY}" bpm-offset LN:BPM1:POSITION:X 0.004 <<'PY'
import json, math, sys
from datetime import UTC, datetime
from pathlib import Path
import yaml
from osprey.deployment.container_lifecycle import project_archive_job
from osprey.simulation.apply import persisted_scenario_anchor
from osprey.simulation.session_artifacts import (
    PLOT_DIV_ID,
    payloads_from_report,
    session_plots_request,
)

project, scenario, channel, stepped = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
config = yaml.safe_load((project / "build" / "config.yml").read_text(encoding="utf-8"))
anchor = persisted_scenario_anchor(config, project)
if anchor is None:
    raise SystemExit("FATAL: the scenario state records no anchor")
job = project_archive_job(project, config)
report = job(session_plots_request(["nominal", scenario], [scenario], anchor.astimezone(UTC)))
plots = payloads_from_report(report).get(scenario, {})
if list(plots) != [("step-review", "step-plot")]:
    raise SystemExit(f"FATAL: the job rendered {sorted(plots)}, not the declared plot")
payload = plots[("step-review", "step-plot")]
if payload.artifact_type != "plot_html":
    raise SystemExit(f"FATAL: the plot is a {payload.artifact_type}")
html = payload.content.decode("utf-8")
marker = f'Plotly.newPlot(                        "{PLOT_DIV_ID}",'
traces, _end = json.JSONDecoder().raw_decode(html[html.index(marker) + len(marker):].lstrip())
values = [v for trace in traces if trace.get("name") == channel for v in trace["y"]]
if len(values) < 100 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
    raise SystemExit(f"FATAL: the plot of {channel} holds {len(values)} samples, not all numbers")
held = sum(1 for v in values if abs(v - stepped) < 0.0005)
if not 0 < held < len(values):
    raise SystemExit(f"FATAL: {held} of {len(values)} plotted samples hold the step; the plot shows no step")
print(f"OK: the plot of {channel} holds {len(values)} samples, {held} at the stepped {stepped}")
PY
    echo "== 10g pyorbit: the session plot rendered from the engine image with the deployment down"
    echo "== 10 pyorbit first write: $(grep '^TIMING: ' "${WORK}/first-write-timing.log")"
    for gate in A B; do
        echo "== 10d pyorbit: $(grep '^TIMING: ' "${WORK}/gate-${gate}-timing.log")"
    done
fi

# -- 11. dt4acc: the engine by wheel, dt4acc-lib by pin ----------------------
if wants dt4acc; then
    osprey_in_deploy "${WORK}/down-before-dt4acc.log" down || true
    DT4ACC_LIB="$(dt4acc_lib_pin)"
    scaffold_dt4acc
    echo "== 11 dt4acc: scaffolded ${DEPLOY} with dt4acc-lib ${DT4ACC_LIB}"
    build_dev "${WORK}/build-dt4acc.log" ||
        { tail -80 "${WORK}/build-dt4acc.log" >&2; fatal "osprey build --dev of the dt4acc machine failed"; }
    host_py "$(render_root)/engine-packages.json" <<'PY'
import json, sys
record = json.load(open(sys.argv[1]))
if "dt4acc" not in record["engines"]:
    raise SystemExit(f"FATAL: the engine record names no 'dt4acc': {record['engines']}")
print(f"OK: the engine record names {sorted(record['engines'])} in {record['image']}")
PY
    DT4ACC_REF="$(record_field image)"
    # The image's own record of what the declaration installed, written by the
    # install layer's carried-distribution check, and the versions it holds.
    "${RUNTIME}" run --rm "${DT4ACC_REF}" python -c '
import json
from importlib.metadata import version
record = json.load(open("/opt/osprey/engine-packages.json"))
names = ("dt4acc-lib", "osprey-dt4acc", "accelerator-toolbox")
print(json.dumps({"installed": record["distributions"], "versions": {n: version(n) for n in names}}))
' >"${WORK}/dt4acc-image.json" ||
        fatal "the image ${DT4ACC_REF} gave no record of its engine install or no version of dt4acc-lib, the engine or pyAT"
    host_py "${WORK}/dt4acc-image.json" "${WORKTREE_ROOT}/uv.lock" "${DT4ACC_LIB}" \
        "${DT4ACC_ENGINE_VERSION}" <<'PY'
import json, sys, tomllib
found = json.load(open(sys.argv[1]))
lock = tomllib.load(open(sys.argv[2], "rb"))
lib, engine = sys.argv[3], sys.argv[4]
locked = {p["version"] for p in lock["package"] if p["name"] == "accelerator-toolbox"}
if len(locked) != 1:
    raise SystemExit(f"FATAL: the lock holds pyAT at {sorted(locked)}, not one version")
pyat = locked.pop()
installed, versions = found["installed"], found["versions"]
for name, want in (("dt4acc-lib", lib), ("osprey-dt4acc", engine)):
    if name not in installed or versions[name] != want:
        raise SystemExit(f"FATAL: the declaration installed {installed}; {name} is {versions[name]}, not {want}")
if "accelerator-toolbox" in installed or versions["accelerator-toolbox"] != pyat:
    raise SystemExit(f"FATAL: the engine install moved pyAT: the image holds {versions['accelerator-toolbox']},"
                     f" the lock {pyat}; the declaration installed {installed}")
print(f"OK: the declaration installed {installed}; pyAT stays {pyat}")
PY
    echo "== 11a dt4acc: built ${DT4ACC_REF} with dt4acc-lib ${DT4ACC_LIB}; no carried distribution moved"

    osprey_in_deploy "${WORK}/up-dt4acc.log" up -d --dev ||
        { tail -80 "${WORK}/up-dt4acc.log" >&2; fatal "osprey up -d --dev of the dt4acc machine failed"; }
    dt4acc_response_moves "$(render_root)" "${DT4ACC_CORRECTOR}" | tee "${WORK}/dt4acc-response.log"
    echo "== 11b dt4acc: a corrector write moves every monitor by the response matrix within 1 %"
    osprey_in_deploy "${WORK}/down-dt4acc.log" down || true
fi

echo "PASS: engine-package lane (${CASES})"
