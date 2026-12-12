"""The entrypoint's root phase: mounted-group membership.

``entrypoint.sh`` runs as root and drops to ``osprey`` with ``gosu``. Two
properties of that root phase are load-bearing for the audit trail and are
asserted here:

**The group join.** ``gosu`` re-derives the dropped process's supplementary
groups from the image's ``/etc/group``, so a group granted at runtime (compose
``group_add:``) reaches the container's initial process and is discarded at the
drop. The bind-mounted spool subdir and facility bundle are owned by a HOST
group, and the dropped process reaches them through membership rather than
ownership — so the group has to be in ``/etc/group`` and ``osprey`` has to be
in it before ``exec gosu``. The set of directories is named by the render
(``OSPREY_SPOOL_DIR``, ``OSPREY_CONTROL_CONTEXT_DIR``,
``OSPREY_CONTROL_CONTEXT_TREE``, ``OSPREY_FACILITY_BUNDLE_DIR``,
``OSPREY_ARIEL_MIRROR_DIR``, ``OSPREY_SIMULATOR_LOG_DIR``,
``OSPREY_GUARDED_RUN_DIR``, ``OSPREY_CANOPY_VALUE_SETS_DIR``)
and the gid is stat'd off the mount, never passed in. Root and system gids are refused, because a mount
that presents one must not hand the agent's user a privileged group. The join
grants membership and says only that. Whether a directory actually grants the
access the render named it for is a separate question, asked per VARIABLE by
``probe_mounted_dir`` — outside the join, so that the join's seen-gid early
return cannot swallow the second bind of a pair carved out of one host tree —
and answered by access rather than membership: ``-w`` and ``-x`` for the
written binds, ``-r`` and ``-x`` for the read-only tree.

Everything here is script logic, so nothing is Linux-gated and nothing needs a
container: the run happens against stub ``stat``/``getent``/``groupadd``/
``usermod``/``gosu`` executables on a PATH that holds nothing else, with
fabricated gids in a stub's lookup table rather than real ``chown``ed
directories (which would need root). ``tests/cli/test_entrypoint_script.py``
owns the complementary assertions — that this script ships into the render
verbatim, and the regen/restore/hand-back order.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from osprey.deployment.control_identity import validate_identity

#: The shipped template, which is what a build copies into the render.
TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "osprey"
    / "templates"
    / "project"
    / "entrypoint.sh"
)

#: The script's own last line. Dropping it is what turns the shipped file into
#: something a test can source for one of its functions.
MAIN_INVOCATION = 'main "$@"'

#: The variables the render names, and the only ones the join may read.
BUNDLE_VAR = "OSPREY_FACILITY_BUNDLE_DIR"
MIRROR_VAR = "OSPREY_ARIEL_MIRROR_DIR"
#: The simulator's model logs, appended to by every container serving the
#: simulated machine, each under its own uid.
SIMULATOR_LOG_VAR = "OSPREY_SIMULATOR_LOG_DIR"
#: Guarded runs' per-target locks, shared by every container that
#: runs the agent, each under its own uid.
GUARDED_RUN_VAR = "OSPREY_GUARDED_RUN_DIR"
#: The screen viewer's saved value sets, read and replaced by every web
#: terminal, each under its own uid.
VALUE_SETS_VAR = "OSPREY_CANOPY_VALUE_SETS_DIR"
#: Programs' write-authorization requests, bound READ-ONLY into every web
#: terminal, which shows them on the approve card. Outside ``var/``.
WRITE_REQUESTS_VAR = "OSPREY_WRITE_REQUESTS_DIR"
#: The programs' whole write ledger, bound READ-ONLY into every web terminal for
#: their self-issued grants. Outside ``var/``.
WRITE_LEDGER_VIEW_VAR = "OSPREY_WRITE_LEDGER_VIEW_DIR"
#: An admin terminal's own live-switch directory, bound READ-ONLY at the
#: variable's path. Outside ``var/``.
LIVE_SWITCHES_VAR = "OSPREY_LIVE_SWITCHES_DIR"
#: The control-target bind this container WRITES: one owner directory, the
#: account this service acts for.
CONTROL_DIR_VAR = "OSPREY_CONTROL_CONTEXT_DIR"
#: The control-target bind this container only READS: the whole tree, bound
#: read-only, out of which lanes and the dispatch worker resolve owners.
CONTROL_TREE_VAR = "OSPREY_CONTROL_CONTEXT_TREE"
#: The agent record's spool, appended to by every source under its own uid,
#: and the embedded record directory beside it.
AGENT_RECORD_SPOOL_VAR = "OSPREY_AGENT_RECORD_SPOOL_ROOT"
AGENT_RECORD_DIR_VAR = "OSPREY_AGENT_RECORD_DIR"
#: The archive root, the lasting half of the audit trail: agent-record exports
#: into it and the archive service copies into it, each under its own uid.
AGENT_RECORD_ARCHIVE_VAR = "OSPREY_AGENT_RECORD_ARCHIVE_DIR"
#: This container's own spool directory (``var/spool/<identity>``) and state
#: directory (``var/state/<identity>``).
SPOOL_VAR = "OSPREY_SPOOL_DIR"
STATE_VAR = "OSPREY_STATE_DIR"
RENDER_NAMED_VARS = frozenset(
    {
        CONTROL_DIR_VAR,
        CONTROL_TREE_VAR,
        BUNDLE_VAR,
        MIRROR_VAR,
        SIMULATOR_LOG_VAR,
        GUARDED_RUN_VAR,
        VALUE_SETS_VAR,
        WRITE_REQUESTS_VAR,
        WRITE_LEDGER_VIEW_VAR,
        LIVE_SWITCHES_VAR,
        AGENT_RECORD_SPOOL_VAR,
        AGENT_RECORD_DIR_VAR,
        AGENT_RECORD_ARCHIVE_VAR,
        SPOOL_VAR,
        STATE_VAR,
    }
)
#: The one LIST the render names: every state directory an application
#: container declares, colon-separated, each joined, probed and pruned exactly
#: as a single-directory variable is.
APP_STATE_VAR = "OSPREY_APP_STATE_DIRS"
#: The settings-change request store's root and the terminal's login, read
#: together: the join reaches the store only through the login's own binds
#: under the root, never through the root itself.
STORE_ROOT_VAR = "OSPREY_SETTINGS_CHANGES_DIR"
TERMINAL_USER_VAR = "OSPREY_TERMINAL_USER"

#: Who this container acts as, and the staged module that makes uid 1000 say so.
IDENTITY_VAR = "OSPREY_CONTROL_IDENTITY"
IDENTITY_MODULE_VAR = "OSPREY_CONTROL_IDENTITY_MODULE"
#: What a non-root start exports for ``/health`` when it could not apply one.
IDENTITY_SKIPPED_VAR = "OSPREY_CONTROL_IDENTITY_SKIPPED"

#: Stand-in the stubs print when the variable is not in their environment, so
#: "absent" and "empty" are distinguishable in an assertion.
UNSET = "<unset>"

#: The host's real ``find``, which the ``find`` stub re-runs with the ``-exec``
#: action replaced by ``-print`` so the prune EXPRESSION is evaluated rather
#: than merely recorded. Resolved before PATH is replaced by the stub dir.
REAL_FIND = shutil.which("find") or ""

#: Separator in the ``stat`` stub's gid table. A tab rather than a space
#: because mount paths in these tests deliberately contain spaces.
GID_MAP_SEP = "\t"

#: Where the script reads the container's user-namespace mapping. The sandbox
#: points the script's copy at a fabricated file, because no test host is a
#: rootless container and macOS has no ``/proc`` at all.
UID_MAP_PATH = "/proc/self/uid_map"

#: Where the script reads whether SELinux is enforcing. Re-pointed in every
#: sandbox run, so a test host with a real selinuxfs never answers for the case.
SELINUX_ENFORCE_PATH = "/sys/fs/selinux/enforce"

#: Where the script reads this process's security context. Re-pointed in every
#: sandbox run for the same reason: a Linux runner's real file is readable.
PROC_ATTR_PATH = "/proc/self/attr/current"

#: The kernel's spelling of "no user namespace": container root is host root.
IDENTITY_UID_MAP = "         0          0 4294967295\n"

#: rootless podman with the default subuid layout: the invoking host user
#: (here uid 1000) is container root; everything else maps into a subuid range.
ROOTLESS_UID_MAP = "         0       1000          1\n         1     100000      65536\n"


@pytest.fixture(scope="module")
def text() -> str:
    return TEMPLATE.read_text()


def _dispatcher_body(text: str) -> str:
    """``join_mounted_groups``'s body: the one place that decides which
    directories are joined and probed, and with which access."""
    start = text.index("join_mounted_groups() {")
    return text[start : text.index("\n}", start)]


def _hand_back_body(text: str) -> str:
    """``hand_back_state_zone``'s body: the one place that decides which
    directories the ownership sweep is allowed to reach."""
    start = text.index("hand_back_state_zone() {")
    return text[start : text.index("\n}", start)]


# ── the shipped text ─────────────────────────────────────────────────────────


class TestScriptShape:
    """Invariants that are true of the source, container or no container."""

    def test_posix_syntax(self):
        """``sh -n`` is the gate that catches a typo before an image is built
        around it. This runs as PID 1 in a slim image with no bash, so a
        bashism is a boot failure, not a style problem."""
        result = subprocess.run(
            ["/bin/sh", "-n", str(TEMPLATE)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr

    def test_no_bashisms_in_the_added_step(self, text: str):
        """``sh -n`` under a shell that happens to be bash would accept several
        of these, so they are named explicitly."""
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        for bashism in ("[[", "declare ", "local ", "function ", "+=("):
            assert bashism not in code, f"bashism in a POSIX sh script: {bashism!r}"

    def test_no_writer_marker_is_named(self, text: str):
        """One store, one writer: the root phase has no marker of its own."""
        assert "OSPREY_AUDIT_WRITER" not in text

    def test_the_join_precedes_the_drop(self, text: str):
        join = text.index("\n    join_mounted_groups")
        drop = text.index('exec gosu osprey "$@"')
        assert join < drop, "the group join runs after gosu, where it grants nothing"

    def test_the_join_reads_only_the_render_named_variables(self, text: str):
        """Named by the render, never guessed: this script reads no config.

        Scanned over the WHOLE mounted-group section — both the dispatcher and
        ``join_mounted_group``, which is where every read that decides what
        gets stat'd and joined actually lives. A slice of the dispatcher alone
        would let a fourth variable steer the join from inside the worker.
        The set is a deliberate allowlist: widening it means adding exactly
        one name here, never loosening the scan."""
        start = text.index("join_mounted_group() {")
        end = text.index("# \u2500\u2500 state-zone hand-back")
        section = text[start:end]
        assert "join_mounted_groups() {" in section, "the slice lost the dispatcher"
        code = "\n".join(line for line in section.splitlines() if not line.lstrip().startswith("#"))
        read = set(re.findall(r"\bOSPREY_[A-Z_]+\b", code))
        named = RENDER_NAMED_VARS | {APP_STATE_VAR, STORE_ROOT_VAR, TERMINAL_USER_VAR}
        assert named <= read, f"a render-named mount is never joined: {read}"
        others = read - named
        assert not others, f"the join reads variables the render does not name: {others}"

    def test_every_render_named_variable_is_joined_and_probed(self, text: str):
        """The dispatcher is the allowlist spelled twice, and both halves have
        to name every variable.

        A join with no probe is the failure this separation exists to end: the
        join returns early for a gid it has already joined, so a directory
        sharing another's group would be reported as fine without anything
        ever asking it a question. A probe with no join is the milder inverse
        — a mount whose group was never granted, warning about an access it
        was never given a chance at.
        """
        body = _dispatcher_body(text)
        for var in sorted(RENDER_NAMED_VARS):
            assert f'join_mounted_group {var} "${{{var}:-}}"' in body, var
            assert re.search(
                rf'probe_mounted_dir {var} "\$\{{{var}:-\}}" (read|write)$',
                body,
                flags=re.MULTILINE,
            ), var

    def test_every_app_state_entry_is_joined_and_probed(self, text: str):
        """The list variable keeps the join-without-probe invariant per ENTRY:
        the dispatcher splits it and hands each entry, under the list's name,
        to the same two helpers every other variable goes through — the same
        entry to both, and a write probe, because the app writes its state."""
        body = _dispatcher_body(text)
        join = re.search(rf'^\s*join_mounted_group {APP_STATE_VAR} "\$(_\w+)"$', body, re.MULTILINE)
        assert join, body
        entry = join.group(1)
        assert re.search(
            rf'^\s*probe_mounted_dir {APP_STATE_VAR} "\${entry}" write$', body, re.MULTILINE
        ), body
        assert f'"${{{APP_STATE_VAR}:-}}"' in body, "the list is not read with a default"

    def test_the_request_store_login_binds_are_joined_and_probed(self, text: str):
        """The store's group reaches the dropped user through the login's own
        two binds: ``changes/<login>``, which the terminal writes, and
        ``decisions/<login>``, which it only reads. The root and its two side
        directories are mount points with no provisioned group, so joining
        them would grant nothing; each bind is joined AND probed, in its own
        mode, with both halves read with a default."""
        body = _dispatcher_body(text)
        assert f'"${{{STORE_ROOT_VAR}:-}}"' in body
        assert f'"${{{TERMINAL_USER_VAR}:-}}"' in body
        root = re.search(rf'^\s*(_\w+)="\$\{{{STORE_ROOT_VAR}:-\}}"$', body, re.MULTILINE)
        login = re.search(rf'^\s*(_\w+)="\$\{{{TERMINAL_USER_VAR}:-\}}"$', body, re.MULTILINE)
        assert root and login, body
        for side, mode in (("changes", "write"), ("decisions", "read")):
            path = f'"${root.group(1)}/{side}/${login.group(1)}"'
            assert f"join_mounted_group {STORE_ROOT_VAR} {path}" in body, side
            assert f"probe_mounted_dir {STORE_ROOT_VAR} {path} {mode}" in body, side
        assert f'join_mounted_group {STORE_ROOT_VAR} "${{{STORE_ROOT_VAR}' not in body, (
            "the store root is joined directly"
        )

    def test_the_read_only_binds_are_the_only_read_probes(self, text: str):
        """The mode is per VARIABLE, not per container: the tree and the
        programs' requests are bound read-only, so a write probe on either would
        report today's "records will be dropped" warning for a directory nothing
        in this container writes — which is the false alarm that made the probe
        a separate helper."""
        body = _dispatcher_body(text)
        read_only = {CONTROL_TREE_VAR, WRITE_REQUESTS_VAR, WRITE_LEDGER_VIEW_VAR, LIVE_SWITCHES_VAR}
        for var in sorted(read_only):
            assert f'probe_mounted_dir {var} "${{{var}:-}}" read' in body, var
        for var in sorted(RENDER_NAMED_VARS - read_only):
            assert f'probe_mounted_dir {var} "${{{var}:-}}" write' in body, var

    def test_the_probe_is_not_nested_in_the_join(self, text: str):
        """Structural, because the reason is structural: the seen-gid early
        return is above the point a nested probe would sit, so a probe inside
        ``join_mounted_group`` silently never runs for the second bind of any
        pair that shares a group — which is every deployment."""
        join = text.index("join_mounted_group() {")
        probe = text.index("probe_mounted_dir() {")
        dispatcher = text.index("join_mounted_groups() {")
        assert join < probe < dispatcher, "the helpers are out of order"
        join_body = "\n".join(
            line for line in text[join:probe].splitlines() if not line.lstrip().startswith("#")
        )
        assert "gosu" not in join_body, "the join still probes; the dispatcher must"

    def test_the_uid_map_is_the_kernels(self, text: str):
        """Read from the one path the kernel states it at — not from the env,
        which is the render's to name and this script's to trust for mounts
        only, and not guessed from the runtime."""
        assert f"UID_MAP={UID_MAP_PATH}\n" in text
        assert not re.search(r"OSPREY_[A-Z_]*UID_MAP", text), "the map path is taken from the env"

    def test_the_selinux_state_is_the_kernels(self, text: str):
        """Read from the paths the kernel states it at, never from the env."""
        assert f"SELINUX_ENFORCE={SELINUX_ENFORCE_PATH}\n" in text
        assert f"PROC_ATTR={PROC_ATTR_PATH}\n" in text
        assert not re.search(r"OSPREY_[A-Z_]*SELINUX", text), "the enforce path is from the env"
        assert not re.search(r"OSPREY_[A-Z_]*PROC_ATTR", text), "the context path is from the env"

    def test_the_gid_is_stat_ed_off_the_mount(self, text: str):
        """Not passed in. A gid rendered into the compose file is the host's
        gid at render time; the mount's is the only one true at start."""
        assert "stat -c '%g'" in text
        assert not re.search(r"OSPREY_[A-Z_]*GID", text), "a gid is being taken from the env"

    def test_the_sweep_prunes_every_group_shared_bind(self, text: str):
        """The deliberate exceptions to the ownership hand-back: every bind
        under ``var/`` the dropped process reaches through group membership
        rather than through ownership, and the read-only tree, which a chown
        could not rewrite even if it wanted to."""
        assert re.search(
            r'find "\$STATE_DIR" "\$@" ! -user osprey -exec chown osprey:osprey \{\} \+',
            text,
        ), "the hand-back no longer applies its optional prune expression"
        body = _hand_back_body(text)
        assert '-path "$_hb_dir" -prune -o' in body, body
        for var in (
            CONTROL_DIR_VAR,
            CONTROL_TREE_VAR,
            SIMULATOR_LOG_VAR,
            GUARDED_RUN_VAR,
            VALUE_SETS_VAR,
            AGENT_RECORD_SPOOL_VAR,
            AGENT_RECORD_DIR_VAR,
            AGENT_RECORD_ARCHIVE_VAR,
            SPOOL_VAR,
            STATE_VAR,
            APP_STATE_VAR,
        ):
            assert f'"${{{var}:-}}"' in body, var

    def test_the_sweep_prunes_only_what_lives_under_the_state_zone(self, text: str):
        """The bundle and the ARIEL mirror are group-shared too, and are
        deliberately NOT pruned: neither is under ``var/``, so the sweep never
        reaches them and a prune for them would be dead weight in the predicate
        that reads like a working exclusion."""
        body = _hand_back_body(text)
        assert BUNDLE_VAR not in body, body
        assert MIRROR_VAR not in body, body

    def test_the_exclusion_says_why(self, text: str):
        """A future reader deleting a prune as dead weight is the failure
        mode, so the comment names every pruned mount and the reason by name."""
        comment = "\n".join(line for line in text.splitlines() if line.lstrip().startswith("#"))
        for var in (
            CONTROL_DIR_VAR,
            CONTROL_TREE_VAR,
            SIMULATOR_LOG_VAR,
            GUARDED_RUN_VAR,
            VALUE_SETS_VAR,
            AGENT_RECORD_SPOOL_VAR,
            AGENT_RECORD_DIR_VAR,
            AGENT_RECORD_ARCHIVE_VAR,
            SPOOL_VAR,
            STATE_VAR,
            APP_STATE_VAR,
        ):
            assert var in comment, var
        assert "membership" in comment.lower()
        assert "ownership" in comment.lower()
        assert "read-only" in comment.lower(), "the tree's own reason is not stated"


# ── the running script ───────────────────────────────────────────────────────


@dataclass
class Run:
    returncode: int
    stderr: str
    order: list[str]
    group_ops: list[str]
    find_args: str
    #: Paths the REAL ``find`` reached when the sweep's own expression was
    #: re-run with ``-print`` in place of the ``-exec`` action: the prune as a
    #: traversal outcome rather than as argv spelling.
    visited: list[str]
    #: argv of every ``python <module> apply ...`` call, one per line.
    apply_calls: list[str]
    #: ``OSPREY_CONTROL_IDENTITY_SKIPPED`` as the command saw it.
    skipped: str


class Sandbox:
    """A rendered-shaped tree plus a PATH that holds only stubs.

    Nothing here touches the host: the gids are entries in a lookup table the
    ``stat`` stub reads, and ``/etc/group`` is a file the ``getent`` and
    ``groupadd`` stubs share. That is what keeps a test about root-only
    mechanics runnable in the ordinary unit lane, on any platform.
    """

    def __init__(self, tmp_path: Path):
        # Resolved, because the script derives STATE_DIR through `pwd -P`
        # while OSPREY_SPOOL_DIR is passed in as given. On macOS pytest hands
        # out /var/folders/... (a symlink to /private/var/...), and an
        # unresolved sandbox would compare a prune pattern against a path that
        # spells the same directory differently — which is exactly the state
        # in which the prune looks right and traverses the spool mount anyway.
        self.tmp = tmp_path.resolve()
        tmp_path = self.tmp
        self.repo = tmp_path / "repo"
        self.render = self.repo / "build"
        self.render.mkdir(parents=True)
        self.script = self.render / "entrypoint.sh"
        self.script.write_text(TEMPLATE.read_text())
        self.script.chmod(0o755)
        self.state = self.repo / "var"
        (self.state / "spool").mkdir(parents=True)

        self.gid_map = tmp_path / "gid-map"
        self.gid_map.write_text("")
        self.group_db = tmp_path / "group-db"
        self.group_db.write_text("root:x:0:\nosprey:x:1000:\n")

    # ── mounts ──────────────────────────────────────────────────────────────

    def spool_mount(self, gid: int, identity: str = "alice") -> Path:
        """The per-identity spool subdir, where compose binds it: under the
        state zone, so the hand-back sweep would reach it but for the prune."""
        return self._mount(self.state / "spool" / identity, gid)

    def bundle_mount(self, gid: int, name: str = "bundle") -> Path:
        """The facility bundle. Its host path is ordinary operator config
        (``facility_knowledge.bundle_path``) and passes through no charset
        normalizer, so it is the mount most likely to carry a space or a glob
        character — and the one these tests use to pin quoting."""
        return self._mount(self.tmp / name, gid)

    def mirror_mount(self, gid: int, name: str = "mirror") -> Path:
        """The deployment's ARIEL qmd mirror: a host-group mount for exactly
        the reason the bundle is, written by this container's own exporter
        after the drop and indexed by the sidecar on the host."""
        return self._mount(self.tmp / name, gid)

    def control_dir_mount(self, gid: int, user: str = "alice") -> Path:
        """The per-owner control-target directory this container writes, where
        compose binds it: under the state zone, beside the spool subdir and
        provisioned the same way (setgid 2770, the host's shared group)."""
        return self._mount(self.state / "agent_data" / "control_target" / user, gid)

    def control_tree_mount(self, gid: int, name: str = "control-tree") -> Path:
        """The whole control-target tree, bound READ-ONLY at a path outside
        ``var/`` — never over this container's own state dir, because the
        hand-back sweep would chown across a read-only bind and fail."""
        return self._mount(self.tmp / name, gid)

    def archive_mount(self, gid: int) -> Path:
        """The archive root, where compose binds it: ``var/archive`` under the
        state zone, setgid and group-shared like the record directory."""
        return self._mount(self.state / "archive", gid)

    def app_state_mount(self, gid: int, service: str, identity: str = "knob-demo") -> Path:
        """One application container's declared state directory, where compose
        binds it: inside its identity's state zone, provisioned setgid and
        group-shared like the zone itself."""
        return self._mount(self.state / "state" / identity / service, gid)

    def _mount(self, path: Path, gid: int) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        with self.gid_map.open("a") as handle:
            handle.write(f"{path}{GID_MAP_SEP}{gid}\n")
        return path

    def existing_group(self, name: str, gid: int) -> None:
        with self.group_db.open("a") as handle:
            handle.write(f"{name}:x:{gid}:\n")

    # ── the run ─────────────────────────────────────────────────────────────

    def run(
        self,
        *,
        uid: int = 0,
        spool_dir: Path | str | None = None,
        control_dir: Path | str | None = None,
        control_tree: Path | str | None = None,
        bundle_dir: Path | str | None = None,
        mirror_dir: Path | str | None = None,
        archive_dir: Path | str | None = None,
        app_state_dirs: str | None = None,
        groupadd_rc: int = 0,
        usermod_rc: int = 0,
        stat_rc: int | None = None,
        stat_out: str | None = None,
        probe_rc: int = 0,
        read_probe_rc: int | None = None,
        traverse_probe_rc: int | None = None,
        uid_map: str | None = None,
        selinux_enforce: str | None = None,
        proc_attr: str | None = None,
        identity: str | None = None,
        module: str | None = "present",
        apply_rc: int = 0,
        with_python: bool = True,
    ) -> Run:
        """``module`` is ``"present"``, ``"unreadable"``, ``"absent"`` (the
        variable names a path that does not exist) or ``None`` (the variable
        is not set). It is only passed when ``identity`` is."""
        # The map is read off a path the script hardcodes, so the sandbox's
        # copy of the script is re-pointed at a file holding the fabricated
        # map — the same move as the stubbed `stat`, for the same reason: the
        # real one answers for the test host, never for the case under test.
        # `None` leaves the real path in, which no test host can read.
        script_text = TEMPLATE.read_text()
        if uid_map is not None:
            uid_map_file = self.tmp / "uid_map"
            uid_map_file.write_text(uid_map)
            assert UID_MAP_PATH in script_text
            script_text = script_text.replace(UID_MAP_PATH, str(uid_map_file))
        # The SELinux state is re-pointed on every run, and the file written
        # only when the case names one: `None` is "no selinuxfs" on every host.
        script_text = self._repoint_selinux(script_text, selinux_enforce, proc_attr)
        self.script.write_text(script_text)
        bindir = self._stubs(
            uid=uid,
            groupadd_rc=groupadd_rc,
            usermod_rc=usermod_rc,
            stat_rc=stat_rc,
            stat_out=stat_out,
            probe_rc=probe_rc,
            read_probe_rc=read_probe_rc,
            traverse_probe_rc=traverse_probe_rc,
            apply_rc=apply_rc,
            with_python=with_python,
        )
        order_log = self.tmp / "order.log"
        group_log = self.tmp / "group.log"
        find_args = self.tmp / "find.args"
        find_visited = self.tmp / "find.visited"
        apply_log = self.tmp / "apply.log"
        skipped_env = self.tmp / "skipped.env"
        for path in (
            order_log,
            group_log,
            find_args,
            find_visited,
            apply_log,
            skipped_env,
        ):
            path.write_text("")

        env = {
            "PATH": str(bindir),
            "ORDER_LOG": str(order_log),
            "GROUP_LOG": str(group_log),
            "FIND_ARGS": str(find_args),
            "FIND_VISITED": str(find_visited),
            "REAL_FIND": REAL_FIND,
            "GID_MAP": str(self.gid_map),
            "GROUP_DB": str(self.group_db),
            "APPLY_LOG": str(apply_log),
        }
        if identity is not None:
            env[IDENTITY_VAR] = identity
            if module is not None:
                env[IDENTITY_MODULE_VAR] = str(self.identity_module(module))
        if spool_dir is not None:
            env[SPOOL_VAR] = str(spool_dir)
        if control_dir is not None:
            env[CONTROL_DIR_VAR] = str(control_dir)
        if control_tree is not None:
            env[CONTROL_TREE_VAR] = str(control_tree)
        if bundle_dir is not None:
            env[BUNDLE_VAR] = str(bundle_dir)
        if mirror_dir is not None:
            env[MIRROR_VAR] = str(mirror_dir)
        if archive_dir is not None:
            env[AGENT_RECORD_ARCHIVE_VAR] = str(archive_dir)
        if app_state_dirs is not None:
            env[APP_STATE_VAR] = app_state_dirs

        command = [
            "/bin/sh",
            "-c",
            f'printf "cmd\\n" >> "{order_log}"; '
            f'printf "%s\\n" "${{{IDENTITY_SKIPPED_VAR}-{UNSET}}}" > "{skipped_env}"',
        ]
        # Waited on until the script exits, with no wall-clock budget: a run of
        # stubs ends on its own however slowly a loaded host starts them, and
        # the per-test timeout is the hang breaker.
        result = subprocess.run(
            ["/bin/sh", str(self.script), *command],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        return Run(
            returncode=result.returncode,
            stderr=result.stderr,
            order=order_log.read_text().split(),
            group_ops=group_log.read_text().splitlines(),
            find_args=find_args.read_text(),
            visited=find_visited.read_text().splitlines(),
            apply_calls=apply_log.read_text().splitlines(),
            skipped=skipped_env.read_text().strip() or UNSET,
        )

    def identity_module(self, state: str) -> Path:
        """A stand-in for the staged module: the ``python`` stub never runs
        it, so only whether the script can read it matters."""
        path = self.tmp / "opt" / "control_identity.py"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            path.chmod(0o644)
            path.unlink()
        if state == "absent":
            return path
        path.write_text("# stand-in\n")
        if state == "unreadable":
            path.chmod(0o000)
        else:
            assert state == "present", state
        return path

    def _repoint_selinux(
        self, script_text: str, selinux_enforce: str | None, proc_attr: str | None
    ) -> str:
        for path, name, content in (
            (SELINUX_ENFORCE_PATH, "selinux-enforce", selinux_enforce),
            (PROC_ATTR_PATH, "proc-attr-current", proc_attr),
        ):
            target = self.tmp / name
            if content is not None:
                target.write_text(content)
            assert path in script_text
            script_text = script_text.replace(path, str(target))
        return script_text

    def call_probe(
        self, var: str, directory: Path | str, mode: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Call ``probe_mounted_dir`` directly, with no dispatcher above it.

        The mode arms the dispatcher cannot reach — every mode it passes is a
        literal — are reachable only from a caller that gets the mode wrong,
        which is what a future edit of this file is. So the shipped script is
        sourced instead of run, with its final ``main "$@"`` invocation
        removed (the one and only edit made to it, and the reason the function
        is still defined when the source returns), and the helper is then
        called the way that edit would call it. ``set -eu`` comes along with
        the source, so a call that aborts the shell aborts this one too.
        """
        sourced = self.tmp / "sourced-entrypoint.sh"
        text = TEMPLATE.read_text().rstrip()
        assert text.endswith(MAIN_INVOCATION), "the script no longer ends in its own call"
        sourced.write_text(self._repoint_selinux(text[: -len(MAIN_INVOCATION)], None, None))
        bindir = self._stubs(
            uid=0,
            groupadd_rc=0,
            usermod_rc=0,
            stat_rc=None,
            stat_out=None,
            probe_rc=0,
        )
        group_log = self.tmp / "group.log"
        group_log.write_text("")
        call = 'probe_mounted_dir "$2" "$3"' + (' "$4"' if mode is not None else "")
        argv = ["_", str(sourced), var, str(directory)]
        if mode is not None:
            argv.append(mode)
        return subprocess.run(
            ["/bin/sh", "-c", f'. "$1"\n{call}\n', *argv],
            capture_output=True,
            text=True,
            check=False,
            env={
                "PATH": str(bindir),
                "GROUP_LOG": str(group_log),
                "GID_MAP": str(self.gid_map),
                "GROUP_DB": str(self.group_db),
            },
        )

    def _stubs(
        self,
        *,
        uid: int,
        groupadd_rc: int,
        usermod_rc: int,
        stat_rc: int | None,
        stat_out: str | None,
        probe_rc: int,
        read_probe_rc: int | None = None,
        traverse_probe_rc: int | None = None,
        apply_rc: int = 0,
        with_python: bool = True,
    ) -> Path:
        bindir = self.tmp / "bin"
        bindir.mkdir(exist_ok=True)

        def write(name: str, body: str) -> None:
            path = bindir / name
            path.write_text("#!/bin/sh\n" + body)
            path.chmod(0o755)

        write("date", 'printf "1970-01-01T00:00:00Z\\n"\n')
        write(
            "dirname",
            'if [ "$1" = "--" ]; then shift; fi\n'
            'case "$1" in\n'
            '  */*) printf "%s\\n" "${1%/*}" ;;\n'
            '  *) printf ".\\n" ;;\n'
            "esac\n",
        )
        write("id", f'if [ "$1" = "-u" ]; then printf "{uid}\\n"; fi\nexit 0\n')
        # Two callers. `python <module> apply ...` is the identity step: it is
        # recorded under its own token and argv, answered from a knob, and
        # must not read stdin. Anything
        # else is the maintenance heredoc.
        write(
            "python",
            'if [ "$2" = "apply" ]; then\n'
            '  printf "apply\\n" >> "$ORDER_LOG"\n'
            '  printf "%s\\n" "$*" >> "$APPLY_LOG"\n'
            f"  exit {apply_rc}\n"
            "fi\n"
            'printf "python\\n" >> "$ORDER_LOG"\n'
            "while IFS= read -r line; do :; done\n"
            "exit 0\n",
        )
        # `find <state> [-path <spool> -prune -o] ! -user osprey -exec chown ...`
        # The argv is recorded, and then the SAME expression is re-run through
        # the host's real find with everything from the ownership predicate on
        # replaced by `-print`: the prune is evaluated, so a prune that is
        # spelled right and matches nothing (an unresolved path, a glob
        # character in the spool path) shows up as a visited spool mount
        # rather than as a green test. The ownership predicate cannot come
        # along — `! -user osprey` needs an `osprey` account, which no test
        # host has.
        write(
            "find",
            'target="$1"\n'
            'printf "find\\n" >> "$ORDER_LOG"\n'
            'printf "%s\\n" "$*" > "$FIND_ARGS"\n'
            'case "$*" in\n'
            '  *-exec*) chown osprey:osprey "$target" ;;\n'
            "esac\n"
            '[ -n "$REAL_FIND" ] || exit 0\n'
            "n=$#\n"
            "i=0\n"
            'while [ "$i" -lt "$n" ]; do\n'
            "  a=$1\n"
            "  shift\n"
            "  i=$((i + 1))\n"
            '  if [ "$a" = "!" ]; then\n'
            '    while [ "$i" -lt "$n" ]; do\n'
            "      shift\n"
            "      i=$((i + 1))\n"
            "    done\n"
            "    break\n"
            "  fi\n"
            '  set -- "$@" "$a"\n'
            "done\n"
            '"$REAL_FIND" "$@" -print > "$FIND_VISITED" 2> /dev/null\n'
            "exit 0\n",
        )
        write("chown", 'printf "chown\\n" >> "$ORDER_LOG"\nexit 0\n')
        # Two callers, and they must stay distinguishable. `gosu osprey test
        # -<bit> <dir>` is `probe_mounted_dir` asking whether the mount grants
        # the access the render named it for, answered from a knob because
        # really switching users needs root; anything else is the privilege
        # drop at the end of main(). One knob per BIT, because the read probe
        # asks two questions and a directory can answer them differently — a
        # traversable tree whose names cannot be listed is a real mode, and
        # one rc for both would make it untestable. Unset bits inherit
        # ``probe_rc``, so "this mount grants nothing" stays one argument.
        read_rc = probe_rc if read_probe_rc is None else read_probe_rc
        traverse_rc = probe_rc if traverse_probe_rc is None else traverse_probe_rc
        write(
            "gosu",
            'if [ "$2" = "test" ]; then\n'
            '  printf "probe %s %s %s\\n" "$1" "$3" "$4" >> "$GROUP_LOG"\n'
            '  case "$3" in\n'
            f"    -w) exit {probe_rc} ;;\n"
            f"    -r) exit {read_rc} ;;\n"
            f"    *) exit {traverse_rc} ;;\n"
            "  esac\n"
            "fi\n"
            'printf "gosu %s\\n" "$1" >> "$ORDER_LOG"\n'
            'shift\nexec "$@"\n',
        )
        if not with_python:
            (bindir / "python").unlink()
        # `stat -c %g <dir>`: the fabricated gid table, so no test needs root.
        # TAB-separated, because the paths in it deliberately contain spaces.
        if stat_rc is not None:
            stat_body = f"exit {stat_rc}\n"
        elif stat_out is not None:
            stat_body = f"printf '%s\\n' {shlex.quote(stat_out)}\nexit 0\n"
        else:
            stat_body = (
                'for a in "$@"; do target="$a"; done\n'
                "while IFS='" + GID_MAP_SEP + "' read -r path gid; do\n"
                '  if [ "$path" = "$target" ]; then printf "%s\\n" "$gid"; exit 0; fi\n'
                'done < "$GID_MAP"\n'
                "exit 1\n"
            )
        write("stat", stat_body)
        # `getent group <gid>`: the shared /etc/group stand-in.
        write(
            "getent",
            'printf "getent %s\\n" "$2" >> "$GROUP_LOG"\n'
            "while IFS=: read -r name pw gid rest; do\n"
            '  if [ "$gid" = "$2" ]; then printf "%s:%s:%s:%s\\n" "$name" "$pw" "$gid" "$rest"; exit 0; fi\n'
            'done < "$GROUP_DB"\n'
            "exit 2\n",
        )
        # `groupadd --gid <gid> <name>`
        write(
            "groupadd",
            'printf "groupadd %s %s\\n" "$2" "$3" >> "$GROUP_LOG"\n'
            'printf "groupadd\\n" >> "$ORDER_LOG"\n'
            + ('printf "%s:x:%s:\\n" "$3" "$2" >> "$GROUP_DB"\n' if groupadd_rc == 0 else "")
            + f"exit {groupadd_rc}\n",
        )
        # `usermod --append --groups <group> <user>`
        write(
            "usermod",
            'printf "usermod %s %s\\n" "$3" "$4" >> "$GROUP_LOG"\n'
            'printf "usermod\\n" >> "$ORDER_LOG"\n'
            f"exit {usermod_rc}\n",
        )
        return bindir


@pytest.fixture()
def sandbox(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


def _groupadds(run: Run) -> list[str]:
    return [op for op in run.group_ops if op.startswith("groupadd ")]


def _usermods(run: Run) -> list[str]:
    return [op for op in run.group_ops if op.startswith("usermod ")]


def _probes(run: Run) -> list[str]:
    return [op for op in run.group_ops if op.startswith("probe ")]


def _joins(run: Run) -> list[str]:
    """Every group-table operation, probes excluded.

    "No join happened" can no longer be spelled ``group_ops == []``: the probe
    is outside the join and runs for every render-named directory that exists,
    including one whose join was refused — which is exactly the case an
    operator most needs told about.
    """
    return [op for op in run.group_ops if not op.startswith("probe ")]


def _warnings(run: Run) -> list[str]:
    return [line for line in run.stderr.splitlines() if "WARNING:" in line]


class TestTheGroupJoin:
    """``osprey`` gets the mount's group before ``gosu``, or not at all."""

    def test_the_spool_mount_group_is_created_and_joined(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]
        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]

    def test_the_join_happens_before_the_privilege_drop(self, sandbox: Sandbox):
        """After ``exec gosu`` nothing runs, and gosu has already read
        ``/etc/group`` — a join afterwards would grant the served process
        nothing at all."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert "usermod" in run.order, run.order
        assert run.order.index("usermod") < run.order.index("gosu"), run.order

    def test_an_existing_group_entry_is_reused(self, sandbox: Sandbox):
        """The image may already know the gid — a second boot of the same
        container certainly does. Re-running must add membership, not fail."""
        spool = sandbox.spool_mount(gid=3000)
        sandbox.existing_group("hostshared", 3000)

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == [], "a group was created for a gid that already had one"
        assert _usermods(run) == ["usermod hostshared osprey"]

    def test_the_bundle_mount_is_joined_too(self, sandbox: Sandbox):
        """The step is generalized: the facility bundle is a host-group mount
        for exactly the same reason the spool subdir is."""
        spool = sandbox.spool_mount(gid=3000)
        bundle = sandbox.bundle_mount(gid=4000)

        run = sandbox.run(spool_dir=spool, bundle_dir=bundle)

        assert run.returncode == 0, run.stderr
        # The spool is joined after the bundle and the mirror.
        assert _groupadds(run) == [
            "groupadd 4000 osprey-mount-4000",
            "groupadd 3000 osprey-mount-3000",
        ]
        assert _usermods(run) == [
            "usermod osprey-mount-4000 osprey",
            "usermod osprey-mount-3000 osprey",
        ]

    def test_one_entry_per_distinct_gid(self, sandbox: Sandbox):
        """The spool subdir and the bundle usually share the host group; the
        second one must not be joined twice."""
        spool = sandbox.spool_mount(gid=3000)
        bundle = sandbox.bundle_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, bundle_dir=bundle)

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]
        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]

    def test_the_mirror_mount_is_joined_too(self, sandbox: Sandbox):
        """The ARIEL mirror is the third host-group mount: the exporter that
        writes it runs as the DROPPED user, so a `group_add:` alone (which
        gosu discards) left every entry enhanced from a terminal unwritable
        or root-owned on the host."""
        spool = sandbox.spool_mount(gid=3000)
        mirror = sandbox.mirror_mount(gid=5000)

        run = sandbox.run(spool_dir=spool, mirror_dir=mirror)

        assert run.returncode == 0, run.stderr
        # The spool is joined after the bundle and the mirror.
        assert _groupadds(run) == [
            "groupadd 5000 osprey-mount-5000",
            "groupadd 3000 osprey-mount-3000",
        ]
        assert _usermods(run) == [
            "usermod osprey-mount-5000 osprey",
            "usermod osprey-mount-3000 osprey",
        ]
        assert f"for {MIRROR_VAR}={mirror}" in run.stderr, run.stderr

    def test_mirror_and_bundle_on_one_gid_join_once(self, sandbox: Sandbox):
        """The deploy provisions both shared directories as the same user, so
        they usually carry one group; the dedup covers the third mount too."""
        spool = sandbox.spool_mount(gid=3000)
        bundle = sandbox.bundle_mount(gid=4000)
        mirror = sandbox.mirror_mount(gid=4000)

        run = sandbox.run(spool_dir=spool, bundle_dir=bundle, mirror_dir=mirror)

        assert run.returncode == 0, run.stderr
        # The spool is joined after the bundle and the mirror.
        assert _groupadds(run) == [
            "groupadd 4000 osprey-mount-4000",
            "groupadd 3000 osprey-mount-3000",
        ]
        assert _usermods(run) == [
            "usermod osprey-mount-4000 osprey",
            "usermod osprey-mount-3000 osprey",
        ]


class TestMembershipIsNotReportedAsAccess:
    """Membership is never reported as the access it was granted for.

    The two are separate lines from separate steps: the join says what it did
    to ``/etc/group``, and ``probe_mounted_dir`` says whether the directory
    actually grants the access the render named it for.
    """

    def test_the_probe_runs_after_the_usermod_and_asks_as_osprey(self, sandbox: Sandbox):
        """Membership is the mechanism; write access to the mount is the
        property the audit trail depends on, and they are not the same thing —
        a 2700 directory, a read-only bind and an id-mapped mount all accept
        the usermod and refuse the write. ``gosu`` re-reads ``/etc/group``, so
        the probe sees the membership just granted."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert run.group_ops == [
            "getent 3000",
            "groupadd 3000 osprey-mount-3000",
            "usermod osprey-mount-3000 osprey",
            f"probe osprey -w {spool}",
            f"probe osprey -x {spool}",
        ], run.group_ops

    def test_a_successful_join_says_joined(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert (
            f"joined osprey to group osprey-mount-3000 (gid 3000) for {SPOOL_VAR}={spool}"
            in run.stderr
        ), run.stderr
        assert _warnings(run) == [], run.stderr

    def test_an_unwritable_mount_warns_beside_the_membership_line(self, sandbox: Sandbox):
        """The reachable steady state this catches: a container that logs a
        success line at boot, serves normally, and writes no spool record at
        all — because every layer below this one (the join, the sweep, the
        envelope writer) also degrades to a log line.

        The membership line stays, because the membership really was granted
        and naming the group is how an operator finds the host directory to
        fix. What must not survive is a log that reads as if the write works.
        """
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1)

        assert run.returncode == 0, run.stderr
        warnings = _warnings(run)
        assert len(warnings) == 1, warnings
        assert "cannot write" in warnings[0]
        assert str(spool) in run.stderr, "the warning does not name the directory"
        assert "gosu" in run.order, "a failed probe blocked the container's boot"

    def test_a_mount_that_cannot_be_entered_fails_the_write_probe_too(self, sandbox: Sandbox):
        """``w`` without ``x`` is the mode a 2760 directory presents, and it is
        not enough: creating an entry needs both, so every record this
        container writes there fails with EACCES while ``test -w`` says yes.
        A one-bit probe reports that directory as good — the silent success
        this helper exists to end."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, traverse_probe_rc=1)

        assert run.returncode == 0, run.stderr
        assert _probes(run) == [
            f"probe osprey -w {spool}",
            f"probe osprey -x {spool}",
        ], _probes(run)
        warnings = _warnings(run)
        assert len(warnings) == 1, warnings
        assert "cannot write/enter" in warnings[0]
        assert str(spool) in warnings[0], "the warning does not name the directory"
        assert "gosu" in run.order, "a failed probe blocked the container's boot"

    def test_the_write_warning_names_the_remap_in_both_its_shapes(self, sandbox: Sandbox):
        """The operator-facing half, as the read arm's warning carries it too.

        An ownership remap is the overwhelmingly common cause of a bind that
        arrives unwritable, and it reaches the container in two shapes that
        look nothing alike in the log: gid 0, refused by name at the privilege
        floor, and the nobody and overflow gids, which pass that floor and die
        at ``groupadd``. An operator told about one shape and stuck on the
        other reads the warning as not applying to them.
        """
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1)

        assert "Docker Desktop" in run.stderr
        assert "gid 0" in run.stderr
        assert "nobody/nogroup" in run.stderr
        assert "overflow" in run.stderr

    def test_the_membership_line_claims_a_membership_and_nothing_more(self, sandbox: Sandbox):
        """It is printed by the join, so it says only what the join did. Any
        wording that also asserted writability would be a claim the join is in
        no position to make — the probe that can make it runs afterwards, once
        per variable, and says so itself when the answer is no."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1)

        joined = [line for line in run.stderr.splitlines() if "joined osprey" in line]
        assert len(joined) == 1, run.stderr
        assert f"group osprey-mount-3000 (gid 3000) for {SPOOL_VAR}={spool}" in joined[0]
        # The wording is judged, not the path: a temp root under a checkout whose
        # name holds "write" would otherwise fail the claim it does not make.
        assert "write" not in joined[0].replace(str(spool), ""), joined[0]

    def test_a_failed_join_does_not_silence_the_next_directory(self, sandbox: Sandbox):
        """The spool subdir and the bundle usually share the host gid. The gid
        is recorded as joined only once a usermod has succeeded, so a failure
        on the first does not make the second look like a duplicate — each
        gets its own warning naming its own variable."""
        spool = sandbox.spool_mount(gid=3000)
        bundle = sandbox.bundle_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, bundle_dir=bundle, usermod_rc=1)

        assert _usermods(run) == [
            "usermod osprey-mount-3000 osprey",
            "usermod osprey-mount-3000 osprey",
        ], "the second directory was skipped as already joined"
        warnings = _warnings(run)
        assert any(SPOOL_VAR in line for line in warnings), warnings
        assert any(BUNDLE_VAR in line for line in warnings), warnings


class TestTheControlContextProbes:
    """Each control-target bind is probed for the access it exists to grant.

    The owner directory is written — every owned write in this container
    stamps it — while the tree is only read, by the lanes and the dispatch
    worker that resolve an owner out of it. They are two mounts of one host
    tree, so they carry one group, which is precisely why the probe cannot
    live inside the join.
    """

    def test_the_owner_directory_is_probed_for_write(self, sandbox: Sandbox):
        control = sandbox.control_dir_mount(gid=3000)

        run = sandbox.run(control_dir=control)

        assert run.returncode == 0, run.stderr
        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]
        assert _probes(run) == [
            f"probe osprey -w {control}",
            f"probe osprey -x {control}",
        ], _probes(run)
        assert _warnings(run) == [], run.stderr

    def test_the_tree_is_probed_for_read_and_traverse(self, sandbox: Sandbox):
        """Both bits, because either alone leaves the tree unusable: readable
        without traversable lists owner names that cannot be opened, and
        traversable without readable opens paths that cannot be enumerated."""
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree)

        assert run.returncode == 0, run.stderr
        assert _probes(run) == [f"probe osprey -r {tree}", f"probe osprey -x {tree}"]
        assert _warnings(run) == [], run.stderr

    def test_the_tree_is_never_write_probed(self, sandbox: Sandbox):
        """It is a read-only bind. A write probe would fail by construction and
        log today's "writes to this path will fail" for a directory nothing in
        this container writes — a warning that is false and, worse, drowns the
        one below it that is true."""
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree, probe_rc=1, read_probe_rc=0, traverse_probe_rc=0)

        assert [op for op in _probes(run) if " -w " in op] == [], _probes(run)
        assert _warnings(run) == [], run.stderr

    def test_an_unreadable_tree_names_the_refusal_the_container_will_serve(self, sandbox: Sandbox):
        """The steady state without this line: every owned write refuses with
        ``control_context_unavailable`` and the boot log looks clean, because
        the bind mounted, the group joined and nothing ever read the tree."""
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree, read_probe_rc=1)

        assert run.returncode == 0, run.stderr
        assert _probes(run) == [f"probe osprey -r {tree}"], (
            "the traverse bit was asked after the read had already refused"
        )
        warnings = _warnings(run)
        assert len(warnings) == 1, warnings
        assert "cannot read/traverse" in warnings[0]
        assert f"{CONTROL_TREE_VAR}={tree}" in warnings[0]
        assert "control_context_unavailable" in run.stderr, run.stderr
        assert "gosu" in run.order, "a failed probe blocked the container's boot"

    def test_a_tree_that_cannot_be_traversed_fails_the_read_probe_too(self, sandbox: Sandbox):
        """``-r`` alone is the mode a 0640 directory presents, and it is not
        enough: nothing under the tree can be opened."""
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree, traverse_probe_rc=1)

        assert _probes(run) == [f"probe osprey -r {tree}", f"probe osprey -x {tree}"]
        assert len(_warnings(run)) == 1, run.stderr
        assert "cannot read/traverse" in _warnings(run)[0]

    def test_the_read_warning_names_the_remap_in_both_its_shapes(self, sandbox: Sandbox):
        """The operator-facing half. A Docker Desktop ownership remap is the
        overwhelmingly common cause, and it arrives in two shapes that look
        nothing alike in the log above: gid 0, which the floor refuses by
        name, and the nobody/overflow gids, which sail past the floor and die
        at ``groupadd``. Naming only one leaves half the operators stuck."""
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree, read_probe_rc=1)

        assert "Docker Desktop" in run.stderr
        assert "gid 0" in run.stderr
        assert "nobody/nogroup" in run.stderr
        assert "overflow" in run.stderr

    def test_both_binds_are_probed_when_they_share_one_gid(self, sandbox: Sandbox):
        """The tree is the owner directory's parent on the host, so they carry
        one group in every deployment this provisions. The join runs once —
        the seen-gid return is doing its job — and both probes still run,
        which is the whole reason the probe is not inside the join."""
        control = sandbox.control_dir_mount(gid=3000)
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_dir=control, control_tree=tree)

        assert run.returncode == 0, run.stderr
        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"], "joined twice"
        assert _probes(run) == [
            f"probe osprey -w {control}",
            f"probe osprey -x {control}",
            f"probe osprey -r {tree}",
            f"probe osprey -x {tree}",
        ], _probes(run)

    def test_the_tree_is_still_probed_when_the_owner_dir_took_the_gid(self, sandbox: Sandbox):
        """The live shape: the owner directory is joined first and records the
        gid, so the tree's join returns before it reaches any group work."""
        control = sandbox.control_dir_mount(gid=3000)
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_dir=control, control_tree=tree)

        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]
        assert _probes(run) == [
            f"probe osprey -w {control}",
            f"probe osprey -x {control}",
            f"probe osprey -r {tree}",
            f"probe osprey -x {tree}",
        ], _probes(run)
        assert _warnings(run) == [], run.stderr

        refused = sandbox.run(control_dir=control, control_tree=tree, read_probe_rc=1)

        assert "cannot read/traverse" in refused.stderr, refused.stderr

    def test_a_refused_join_is_still_probed(self, sandbox: Sandbox):
        """Access, never membership. A gid the floor refuses is exactly the
        directory an operator most needs an answer about, and a bind can be
        reachable with no group at all — already owned by ``osprey``, or
        world-readable — so a refused join with a passing probe is not a
        failure and is reported as none."""
        tree = sandbox.control_tree_mount(gid=0)

        run = sandbox.run(control_tree=tree)

        assert run.returncode == 0, run.stderr
        assert _joins(run) == [], "osprey was added to gid 0"
        assert _probes(run) == [f"probe osprey -r {tree}", f"probe osprey -x {tree}"]
        assert len(_warnings(run)) == 1, "the passing probe added a warning of its own"
        assert "gid 0" in _warnings(run)[0]

    def test_an_unset_control_bind_probes_nothing(self, sandbox: Sandbox):
        """A single-user deployment mounts neither, and a dispatch worker only
        the tree. Silence is the correct output, not a warning per absence."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert _probes(run) == [
            f"probe osprey -w {spool}",
            f"probe osprey -x {spool}",
        ], _probes(run)

    def test_a_control_bind_naming_a_missing_path_probes_nothing(self, sandbox: Sandbox):
        """The join has already said the path is not there; a second line from
        the probe would be noise, and probing a path that does not exist would
        warn about permissions that are not the problem."""
        missing = sandbox.tmp / "never-bound"

        run = sandbox.run(control_tree=missing)

        assert run.returncode == 0, run.stderr
        assert _probes(run) == []
        assert f"{CONTROL_TREE_VAR}={missing} is not a directory" in run.stderr

    def test_a_control_path_with_a_space_reaches_the_probe_whole(self, sandbox: Sandbox):
        """The owner segment is an identity, and identities carry spaces. A
        lost pair of quotes turns one directory into two arguments and the
        probe answers for neither."""
        control = sandbox.control_dir_mount(gid=3000, user="alice smith")
        tree = sandbox.control_tree_mount(gid=3000, name="control tree *[1] $HOME")

        run = sandbox.run(control_dir=control, control_tree=tree)

        assert run.returncode == 0, run.stderr
        assert _probes(run) == [
            f"probe osprey -w {control}",
            f"probe osprey -x {control}",
            f"probe osprey -r {tree}",
            f"probe osprey -x {tree}",
        ], "a probe saw a truncated path"


LABELLED = "system_u:system_r:container_t:s0:c123,c456\0"


class TestTheSelinuxHint:
    """A failed access probe names the SELinux label as a cause to check,
    on a host that confines this container with SELinux, and only there."""

    HINT = "container_file_t"

    # The kernel's shape: selinuxfs writes the mode with no newline, and the
    # process attribute ends in a NUL, not a newline.

    def test_an_enforcing_host_adds_the_hint_to_the_write_warning(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1, selinux_enforce="1")

        assert run.returncode == 0, run.stderr
        assert self.HINT in run.stderr, run.stderr
        assert "ls -Zd" in run.stderr, run.stderr
        assert "ausearch -m avc -ts recent" in run.stderr, run.stderr
        assert len(_warnings(run)) == 1, run.stderr
        assert "gosu" in run.order, "the hint blocked the container's boot"

    def test_an_enforcing_host_adds_the_hint_to_the_enter_failure(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, traverse_probe_rc=1, selinux_enforce="1")

        assert run.returncode == 0, run.stderr
        assert self.HINT in run.stderr, run.stderr

    def test_an_enforcing_host_adds_the_hint_to_the_read_warning(self, sandbox: Sandbox):
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(control_tree=tree, read_probe_rc=1, selinux_enforce="1")

        assert run.returncode == 0, run.stderr
        assert self.HINT in run.stderr, run.stderr
        assert len(_warnings(run)) == 1, run.stderr

    def test_a_labelled_container_adds_the_hint_when_the_enforce_file_is_masked(
        self, sandbox: Sandbox
    ):
        """Rootless podman can mask selinuxfs inside the container; the
        process's own label still says SELinux confines it."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool,
            probe_rc=1,
            selinux_enforce=None,
            proc_attr=LABELLED,
        )

        assert run.returncode == 0, run.stderr
        assert self.HINT in run.stderr, run.stderr
        assert "SELinux labels this container" in run.stderr, run.stderr
        assert len(_warnings(run)) == 1, run.stderr

    def test_an_unconfined_container_adds_no_hint(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool, probe_rc=1, selinux_enforce=None, proc_attr="unconfined\0"
        )

        assert self.HINT not in run.stderr, run.stderr

    @pytest.mark.parametrize(
        "proc_attr",
        [
            # A super-privileged container.
            pytest.param("system_u:system_r:spc_t:s0\0", id="spc_t"),
            # An unconfined label.
            pytest.param("unconfined_u:unconfined_r:unconfined_t:s0\0", id="unconfined"),
        ],
    )
    def test_an_unconfining_label_adds_no_hint(self, sandbox: Sandbox, proc_attr: str):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool,
            probe_rc=1,
            selinux_enforce=None,
            proc_attr=proc_attr,
        )

        assert "cannot write" in run.stderr, run.stderr
        assert "SELinux" not in run.stderr, run.stderr

    def test_a_container_family_label_adds_the_hint(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool,
            probe_rc=1,
            selinux_enforce=None,
            proc_attr="system_u:system_r:container_init_t:s0:c1,c2\0",
        )

        assert self.HINT in run.stderr, run.stderr
        assert "SELinux labels this container" in run.stderr, run.stderr

    def test_a_permissive_host_adds_no_hint(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1, selinux_enforce="0")

        assert "cannot write" in run.stderr, run.stderr
        assert self.HINT not in run.stderr, run.stderr

    def test_a_permissive_host_silences_a_labelled_container(self, sandbox: Sandbox):
        """A readable enforce file reading 0 means SELinux denies nothing, so
        no SELinux cause is named, whatever the process's label says."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1, selinux_enforce="0", proc_attr=LABELLED)

        assert "cannot write" in run.stderr, run.stderr
        assert self.HINT not in run.stderr, run.stderr
        assert "SELinux" not in run.stderr, run.stderr

    def test_a_host_without_selinuxfs_adds_no_hint(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=1, selinux_enforce=None, proc_attr=None)

        assert "cannot write" in run.stderr, run.stderr
        assert self.HINT not in run.stderr, run.stderr

    def test_a_passing_probe_says_nothing_about_selinux(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, probe_rc=0, selinux_enforce="1")

        assert run.returncode == 0, run.stderr
        assert "SELinux" not in run.stderr, run.stderr


class TestTheProbeSurvivesItsOwnMisuse:
    """A probe called wrongly logs and returns; it never stops the boot.

    Both arms exist for a caller that does not exist yet — the dispatcher
    passes literal modes — so they are exercised by calling the helper the way
    a future edit would get it wrong. Fail-open is the rule for every arm of
    this step: a container that boots with one unchecked directory is strictly
    better than one that refuses to start over an internal mistake.
    """

    def test_an_unknown_mode_is_said_out_loud_and_checks_nothing(self, sandbox: Sandbox):
        """Silence would be indistinguishable in the log from a probe that
        passed, which is the failure the helper was split out to end."""
        control = sandbox.control_dir_mount(gid=3000)

        result = sandbox.call_probe(CONTROL_DIR_VAR, control, "sideways")

        assert result.returncode == 0, result.stderr
        warnings = [line for line in result.stderr.splitlines() if "WARNING:" in line]
        assert len(warnings) == 1, result.stderr
        assert "sideways" in warnings[0], warnings[0]
        assert f"{CONTROL_DIR_VAR}={control}" in result.stderr, result.stderr
        assert "no access was checked" in result.stderr, result.stderr

    def test_a_missing_mode_takes_the_same_arm_rather_than_aborting(self, sandbox: Sandbox):
        """An omitted mode is the likelier spelling of a misspelled one, and
        under ``set -u`` an undefaulted ``$3`` would exit the whole entrypoint
        before the privilege drop — a container that never starts, from a typo
        in a call site."""
        control = sandbox.control_dir_mount(gid=3000)

        result = sandbox.call_probe(CONTROL_DIR_VAR, control)

        assert result.returncode == 0, result.stderr
        assert "no access was checked" in result.stderr, result.stderr


class TestPathsAndNamesAreOneArgument:
    """Every env-derived value reaches stat/test/usermod as a single word.

    ``OSPREY_FACILITY_BUNDLE_DIR`` is the live case: it comes from
    ``facility_knowledge.bundle_path``, which is ordinary operator config and
    passes through no charset normalizer, unlike the spool path. A lost pair of
    quotes turns one directory into two arguments and the whole join degrades
    to a warning about a directory that is right there.
    """

    def test_a_mount_path_with_a_space_is_joined(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000, identity="alice smith")

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"], run.stderr
        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]
        assert _probes(run) == [
            f"probe osprey -w {spool}",
            f"probe osprey -x {spool}",
        ], "the probe saw a truncated path"
        assert f"{SPOOL_VAR}={spool}" in run.stderr

    def test_a_bundle_path_with_shell_metacharacters_is_joined(self, sandbox: Sandbox):
        """A space, a glob character and a ``$`` in one path. None of them may
        be expanded, split or matched — this script runs no ``eval`` and the
        value is data at every one of its five uses."""
        bundle = sandbox.bundle_mount(gid=4000, name="facility bundle *[1] $HOME")

        run = sandbox.run(bundle_dir=bundle)

        assert run.returncode == 0, run.stderr
        assert _usermods(run) == ["usermod osprey-mount-4000 osprey"], run.stderr
        assert _probes(run) == [
            f"probe osprey -w {bundle}",
            f"probe osprey -x {bundle}",
        ]
        assert f"{BUNDLE_VAR}={bundle}" in run.stderr

    def test_a_group_name_from_etc_group_is_one_argument(self, sandbox: Sandbox):
        """The reuse branch takes the name out of ``/etc/group``, which this
        image does not write. Whatever the name column holds goes to
        ``usermod`` as exactly one argument."""
        spool = sandbox.spool_mount(gid=3000)
        sandbox.existing_group("host shared", 3000)

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _usermods(run) == ["usermod host shared osprey"], run.stderr


class TestSkippedTopologies:
    """Absent mounts are ordinary deployments, not errors."""

    def test_unset_variables_join_nothing(self, sandbox: Sandbox):
        """A bare ``docker run`` names neither directory."""
        run = sandbox.run()

        assert run.returncode == 0, run.stderr
        assert run.group_ops == []
        assert "gosu" in run.order

    def test_a_dispatch_worker_without_a_bundle_needs_no_special_case(self, sandbox: Sandbox):
        """Spool mount, no bundle mount: the unset skip covers it."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]

    def test_a_variable_naming_a_missing_path_is_skipped_not_fatal(self, sandbox: Sandbox):
        """Said once, plainly, because a variable pointing at nothing is the
        shape a dropped bind takes — but a container that refuses to boot over
        it is strictly worse than one that logs and starts."""
        missing = sandbox.tmp / "not-mounted"

        run = sandbox.run(spool_dir=missing)

        assert run.returncode == 0, run.stderr
        assert run.group_ops == []
        assert f"{SPOOL_VAR}={missing} is not a directory" in run.stderr
        assert "gosu" in run.order

    def test_a_non_root_start_joins_nothing(self, sandbox: Sandbox):
        """Run with ``--user``: there is no privilege to edit ``/etc/group``
        and no drop to survive."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(uid=1000, spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert run.group_ops == []
        assert run.order == ["cmd"], run.order


class TestTheGidFloor:
    """Root and system gids are refused, loudly, without failing the boot."""

    @pytest.mark.parametrize("gid", [0, 1, 20, 99])
    def test_root_and_system_gids_are_refused(self, sandbox: Sandbox, gid: int):
        """A bind that appears root- or system-owned inside the container is
        the signature of an ownership remap (Docker Desktop's file sharing
        does exactly this), not of a group the deployment meant to share. The
        mount degrades to non-group access rather than growing privilege."""
        spool = sandbox.spool_mount(gid=gid)

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _joins(run) == [], f"osprey was added to gid {gid}"
        assert "gosu" in run.order, "the refusal blocked the container's boot"

    def test_the_refusal_is_one_warning_naming_variable_path_and_gid(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool)

        warnings = [line for line in run.stderr.splitlines() if "WARNING:" in line]
        assert len(warnings) == 1, warnings
        assert SPOOL_VAR in warnings[0]
        assert str(spool) in warnings[0]
        assert "gid 0" in warnings[0]

    def test_the_floor_is_a_floor_not_a_blocklist(self, sandbox: Sandbox):
        """100 is the first gid a distribution hands to a real group, and a
        host group is what these mounts carry."""
        spool = sandbox.spool_mount(gid=100)

        run = sandbox.run(spool_dir=spool)

        assert _usermods(run) == ["usermod osprey-mount-100 osprey"]

    def test_a_refused_spool_gid_does_not_block_the_bundle(self, sandbox: Sandbox):
        """Each directory is judged on its own gid."""
        spool = sandbox.spool_mount(gid=0)
        bundle = sandbox.bundle_mount(gid=4000)

        run = sandbox.run(spool_dir=spool, bundle_dir=bundle)

        assert _usermods(run) == ["usermod osprey-mount-4000 osprey"]


class TestTheFloorInARootlessContainer:
    """gid 0 is joinable exactly when container root is the host user.

    Under rootless podman the invoking host user maps to uid/gid 0 inside, so
    the spool subdir and the bundle that user provisioned (setgid, the user's
    own group) present as gid 0 — the floor's signature for a remap, for a
    reason that does not hold there. The script tells the two apart by the
    kernel's uid map, which is fabricated here: no test host is a rootless
    container, and the logic under test is the guard, not the kernel.
    """

    def test_gid_0_is_joined_when_the_uid_map_is_not_the_identity(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map=ROOTLESS_UID_MAP)

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == [], "gid 0 is `root` in every image's /etc/group"
        assert _usermods(run) == ["usermod root osprey"]
        assert _warnings(run) == [], run.stderr

    def test_a_gid_0_join_is_probed_like_any_other(self, sandbox: Sandbox):
        """Membership in gid 0 is the mechanism; the probe still asks whether
        the write the audit trail depends on actually works."""
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map=ROOTLESS_UID_MAP)

        assert _probes(run) == [
            f"probe osprey -w {spool}",
            f"probe osprey -x {spool}",
        ]
        assert "joined osprey to group root (gid 0" in run.stderr

    def test_the_log_says_why_the_floor_was_lifted(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map=ROOTLESS_UID_MAP)

        lifted = [line for line in run.stderr.splitlines() if "rootless container" in line]
        assert len(lifted) == 1, run.stderr
        assert "joined osprey to group root" in lifted[0]
        assert SPOOL_VAR in lifted[0]
        assert str(spool) in lifted[0]

    def test_the_rootless_join_is_said_once_for_binds_sharing_gid_0(self, sandbox: Sandbox):
        """Every bind the host user provisioned presents as gid 0, so the
        rootless fact belongs to the one join, not to each bind: a start log
        that repeats it per bind reads as a fault where there is none."""
        spool = sandbox.spool_mount(gid=0)
        bundle = sandbox.bundle_mount(gid=0)
        mirror = sandbox.mirror_mount(gid=0)

        run = sandbox.run(
            spool_dir=spool, bundle_dir=bundle, mirror_dir=mirror, uid_map=ROOTLESS_UID_MAP
        )

        lifted = [line for line in run.stderr.splitlines() if "rootless container" in line]
        assert len(lifted) == 1, run.stderr
        assert "joined osprey to group root" in lifted[0]
        assert _usermods(run) == ["usermod root osprey"]
        assert _warnings(run) == [], run.stderr

    def test_gid_0_stays_refused_under_the_identity_map(self, sandbox: Sandbox):
        """A rootful daemon — Docker Desktop's remap included — runs under the
        identity map, and there gid 0 still means the host's root group."""
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map=IDENTITY_UID_MAP)

        assert _joins(run) == [], "osprey was added to gid 0 under the identity map"
        assert len(_warnings(run)) == 1, run.stderr
        assert "gid 0" in _warnings(run)[0]

    def test_gid_0_stays_refused_with_no_readable_map(self, sandbox: Sandbox):
        """No map, no evidence: the default is the answer that grants nothing.
        (This is also what every test above this class runs under.)"""
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map=None)

        assert _joins(run) == []
        assert len(_warnings(run)) == 1, run.stderr

    def test_an_empty_map_is_not_evidence_either(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=0)

        run = sandbox.run(spool_dir=spool, uid_map="")

        assert _joins(run) == []

    @pytest.mark.parametrize("gid", [1, 20, 99])
    def test_the_system_range_stays_refused_in_a_rootless_container(
        self, sandbox: Sandbox, gid: int
    ):
        """Only gid 0 is the host user in a rootless container; a mount that
        presents `daemon` or `dialout` is still not a group the render meant."""
        spool = sandbox.spool_mount(gid=gid)

        run = sandbox.run(spool_dir=spool, uid_map=ROOTLESS_UID_MAP)

        assert _joins(run) == [], f"osprey was added to gid {gid}"
        assert len(_warnings(run)) == 1, run.stderr

    def test_a_host_group_joins_the_same_way_in_a_rootless_container(self, sandbox: Sandbox):
        """The map changes nothing above the floor."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, uid_map=ROOTLESS_UID_MAP)

        assert _usermods(run) == ["usermod osprey-mount-3000 osprey"]

    def test_gid_0_and_a_host_gid_are_each_joined_once(self, sandbox: Sandbox):
        """The spool subdir at gid 0 and a bundle at a host gid — the mixed
        shape a rootless host with one shared bundle group produces."""
        spool = sandbox.spool_mount(gid=0)
        bundle = sandbox.bundle_mount(gid=0)
        mirror = sandbox.mirror_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool, bundle_dir=bundle, mirror_dir=mirror, uid_map=ROOTLESS_UID_MAP
        )

        assert _usermods(run) == ["usermod root osprey", "usermod osprey-mount-3000 osprey"]


class TestTheJoinFailsOpen:
    """Every failure mode logs and continues to the drop."""

    def test_an_unreadable_gid_warns_and_boots(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, stat_rc=1)

        assert run.returncode == 0, run.stderr
        assert "WARNING" in run.stderr
        assert _joins(run) == []
        assert "gosu" in run.order

    def test_a_non_numeric_gid_is_refused(self, sandbox: Sandbox):
        """The digits-only whitelist is what keeps a stat result that is not a
        number out of ``-lt``, out of ``groupadd --gid`` and out of the group
        name. An unreadable gid and an unparseable one are the same refusal."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, stat_out="? (unknown)")

        assert run.returncode == 0, run.stderr
        assert _joins(run) == [], "a non-numeric gid reached the group tools"
        assert len(_warnings(run)) == 1, run.stderr
        assert "gosu" in run.order

    def test_a_malformed_group_line_does_not_reach_usermod(self, sandbox: Sandbox):
        """``usermod --append --groups "" osprey`` would fail, and its warning
        would read as a usermod bug rather than as the corrupt ``/etc/group``
        it is. The reuse branch says which it is."""
        spool = sandbox.spool_mount(gid=3000)
        sandbox.existing_group("", 3000)

        run = sandbox.run(spool_dir=spool)

        assert run.returncode == 0, run.stderr
        assert _usermods(run) == [], "an empty group name reached usermod"
        assert _groupadds(run) == []
        assert "malformed" in run.stderr, run.stderr
        assert "gosu" in run.order

    def test_a_failing_groupadd_warns_and_boots(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, groupadd_rc=1)

        assert run.returncode == 0, run.stderr
        assert "WARNING" in run.stderr
        assert _usermods(run) == [], "membership was claimed for a group that was not created"
        assert "gosu" in run.order

    def test_a_failing_usermod_warns_and_boots(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, usermod_rc=1)

        assert run.returncode == 0, run.stderr
        assert "WARNING" in run.stderr
        assert "gosu" in run.order


class TestTheOwnershipSweep:
    """The hand-back skips the one directory group membership already covers."""

    def test_the_spool_mount_is_pruned(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert f"-path {spool} -prune -o" in run.find_args, run.find_args
        assert "! -user osprey" in run.find_args, run.find_args
        assert "-exec chown osprey:osprey" in run.find_args, run.find_args

    def test_the_rest_of_the_state_zone_is_still_handed_back(self, sandbox: Sandbox):
        """The prune is one directory, not an abandonment of the sweep: root
        writes elsewhere under ``var/`` on the way through and must not keep
        it."""
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(spool_dir=spool)

        assert run.find_args.split()[0] == str(sandbox.state)
        assert "chown" in run.order, run.order
        assert run.order.index("chown") < run.order.index("gosu"), run.order

    def test_the_pruned_mount_is_never_traversed(self, sandbox: Sandbox):
        """The argv above is spelling; this is the outcome. ``-path`` is an
        fnmatch PATTERN rather than a path, so a prune can be textually
        perfect and match nothing — which leaves root chowning the operator's
        host directory on every start, the exact harm the prune exists to
        prevent."""
        spool = sandbox.spool_mount(gid=3000)
        record = spool / "record.jsonl"
        record.write_text("{}\n")
        elsewhere = sandbox.state / "state.json"
        elsewhere.write_text("{}")

        run = sandbox.run(spool_dir=spool)

        assert str(elsewhere) in run.visited, run.visited
        assert str(spool) not in run.visited, run.visited
        assert str(record) not in run.visited, "the sweep walked into the spool mount"

    def test_without_the_prune_the_sweep_would_reach_it(self, sandbox: Sandbox):
        """Non-vacuity for the test above: the same tree, the same sweep, and
        the only difference is that no variable named the mount."""
        spool = sandbox.spool_mount(gid=3000)
        record = spool / "record.jsonl"
        record.write_text("{}\n")

        run = sandbox.run()

        assert str(record) in run.visited, run.visited

    def test_the_archive_is_pruned_and_its_files_keep_group_and_mode(self, sandbox: Sandbox):
        """The archive's files belong to two writers under two uids and reach
        the host through the root's group: the hand-back must never walk into
        it, so a copy keeps the group and the mode its writer gave it."""
        archive = sandbox.archive_mount(gid=3000)
        day = archive / "2026-10-25" / "agent_record"
        day.mkdir(parents=True)
        copy = day / "records.parquet"
        copy.write_bytes(b"PAR1")
        os.chmod(copy, 0o660)
        manifest = archive / "2026-10-25" / "MANIFEST.jsonl"
        manifest.write_text("{}\n")
        os.chmod(manifest, 0o640)
        before = {path: (path.stat().st_gid, path.stat().st_mode) for path in (copy, manifest)}
        elsewhere = sandbox.state / "state.json"
        elsewhere.write_text("{}")

        run = sandbox.run(archive_dir=archive)

        assert f"-path {archive} -prune -o" in run.find_args, run.find_args
        assert str(elsewhere) in run.visited, run.visited
        for path in (archive, day, copy, manifest):
            assert str(path) not in run.visited, f"the sweep walked into {path}"
        after = {path: (path.stat().st_gid, path.stat().st_mode) for path in before}
        assert after == before

    def test_without_the_archive_prune_the_sweep_would_reach_it(self, sandbox: Sandbox):
        """Non-vacuity for the test above: the same tree with no variable
        naming the archive is swept."""
        archive = sandbox.archive_mount(gid=3000)
        copy = archive / "2026-10-25" / "records.parquet"
        copy.parent.mkdir(parents=True)
        copy.write_bytes(b"PAR1")

        run = sandbox.run()

        assert str(copy) in run.visited, run.visited

    def test_no_prune_when_no_spool_mount(self, sandbox: Sandbox):
        """Nothing to exclude, so the sweep is exactly what it was before."""
        run = sandbox.run()

        assert "-prune" not in run.find_args, run.find_args
        assert "! -user osprey" in run.find_args

    def test_no_prune_for_a_variable_naming_a_missing_path(self, sandbox: Sandbox):
        """A prune expression built from a path that is not there would be
        dead weight in the predicate and would hide the misconfiguration."""
        run = sandbox.run(spool_dir=sandbox.tmp / "not-mounted")

        assert "-prune" not in run.find_args, run.find_args

    def test_every_group_shared_bind_gets_its_own_prune(self, sandbox: Sandbox):
        """The owner directory is provisioned exactly as the spool subdir is —
        a host directory at setgid 2770 the container reaches through the group
        — so it earns the same exclusion, and so does the read-only tree."""
        spool = sandbox.spool_mount(gid=3000)
        control = sandbox.control_dir_mount(gid=3000)
        tree = sandbox.control_tree_mount(gid=3000)

        run = sandbox.run(spool_dir=spool, control_dir=control, control_tree=tree)

        for path in (spool, control, tree):
            assert f"-path {path} -prune -o" in run.find_args, run.find_args
        assert "! -user osprey" in run.find_args, run.find_args
        assert "-exec chown osprey:osprey" in run.find_args, run.find_args

    def test_the_pruned_owner_directory_is_never_traversed(self, sandbox: Sandbox):
        """The outcome rather than the spelling. Without it the first start
        chowns the operator's host directory to the container account and drops
        the setgid group the owner resolution depends on — and the next
        ``osprey up`` flips it back, forever."""
        control = sandbox.control_dir_mount(gid=3000)
        record = control / "server_1.json"
        record.write_text("{}\n")
        elsewhere = sandbox.state / "state.json"
        elsewhere.write_text("{}")

        run = sandbox.run(control_dir=control)

        assert str(elsewhere) in run.visited, run.visited
        assert str(control) not in run.visited, run.visited
        assert str(record) not in run.visited, "the sweep walked into the owner directory"

    def test_without_the_prune_the_sweep_would_reach_the_owner_directory(self, sandbox: Sandbox):
        """Non-vacuity for the test above: the same tree, the same sweep, and
        the only difference is that no variable named the mount."""
        control = sandbox.control_dir_mount(gid=3000)
        record = control / "server_1.json"
        record.write_text("{}\n")

        run = sandbox.run()

        assert str(record) in run.visited, run.visited

    def test_no_prune_for_a_control_variable_naming_a_missing_path(self, sandbox: Sandbox):
        """Every pruned variable is guarded the same way, not just the spool
        subdir: a bind the compose file names but the runtime never made is a
        misconfiguration the predicate must not paper over."""
        run = sandbox.run(
            control_dir=sandbox.tmp / "no-owner-dir",
            control_tree=sandbox.tmp / "no-tree",
        )

        assert "-prune" not in run.find_args, run.find_args

    def test_one_missing_bind_does_not_drop_the_other_prunes(self, sandbox: Sandbox):
        """The prunes are independent clauses. A deployment with no tree bind
        (a web terminal writes its owner directory and reads no tree) still
        excludes the two binds it does have."""
        spool = sandbox.spool_mount(gid=3000)
        control = sandbox.control_dir_mount(gid=3000)

        run = sandbox.run(
            spool_dir=spool,
            control_dir=control,
            control_tree=sandbox.tmp / "no-tree",
        )

        assert f"-path {spool} -prune -o" in run.find_args, run.find_args
        assert f"-path {control} -prune -o" in run.find_args, run.find_args
        assert "no-tree" not in run.find_args, run.find_args


# ── the control identity ─────────────────────────────────────────────────────


def _identity_body(text: str) -> str:
    """``apply_control_identity``'s body: the one place the rewrite runs."""
    start = text.index("apply_control_identity() {")
    return text[start : text.index("\n}", start)]


def _non_root_branch(text: str) -> str:
    """The ``--user`` branch of ``main``, up to and including its ``exec``."""
    start = text.index('if [ "$(id -u)" -ne 0 ]; then')
    return text[start : text.index('exec "$@"', start) + len('exec "$@"')]


#: The privilege drop, spelled exactly once in the shipped script.
_EXEC_FORM = re.compile(r'^[ \t]*exec gosu osprey "\$@"$', re.MULTILINE)


class TestTheAppStateDirs:
    """``OSPREY_APP_STATE_DIRS`` names a LIST, and every entry gets what a
    single-directory variable gets: the join, the write probe and the prune."""

    def test_every_entry_is_joined(self, sandbox: Sandbox):
        first = sandbox.app_state_mount(gid=3000, service="knob-demo")
        second = sandbox.app_state_mount(gid=3001, service="knob-cache")

        run = sandbox.run(app_state_dirs=f"{first}:{second}")

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == [
            "groupadd 3000 osprey-mount-3000",
            "groupadd 3001 osprey-mount-3001",
        ]

    def test_every_entry_is_write_probed_even_on_a_shared_gid(self, sandbox: Sandbox):
        """The second entry's gid is already joined, so its join returns early;
        the probe must still ask about it."""
        first = sandbox.app_state_mount(gid=3000, service="knob-demo")
        second = sandbox.app_state_mount(gid=3000, service="knob-cache")

        run = sandbox.run(app_state_dirs=f"{first}:{second}")

        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]
        probes = _probes(run)
        for path in (first, second):
            assert f"probe osprey -w {path}" in probes, probes
            assert f"probe osprey -x {path}" in probes, probes

    def test_an_entry_with_a_space_is_one_directory(self, sandbox: Sandbox):
        spaced = sandbox.app_state_mount(gid=3000, service="knob demo")

        run = sandbox.run(app_state_dirs=str(spaced))

        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]
        assert f"probe osprey -w {spaced}" in _probes(run)

    def test_empty_and_missing_entries_are_skipped_not_fatal(self, sandbox: Sandbox):
        present = sandbox.app_state_mount(gid=3000, service="knob-demo")
        missing = sandbox.state / "state" / "knob-demo" / "gone"

        run = sandbox.run(app_state_dirs=f":{present}::{missing}:")

        assert run.returncode == 0, run.stderr
        assert _groupadds(run) == ["groupadd 3000 osprey-mount-3000"]
        assert f"{APP_STATE_VAR}={missing} is not a directory" in run.stderr
        assert f"-path {missing} " not in run.find_args, run.find_args

    def test_every_entry_is_pruned_and_never_traversed(self, sandbox: Sandbox):
        first = sandbox.app_state_mount(gid=3000, service="knob-demo")
        second = sandbox.app_state_mount(gid=3001, service="knob-cache")
        kept = first / "state.json"
        kept.write_text("{}")
        elsewhere = sandbox.state / "elsewhere.json"
        elsewhere.write_text("{}")

        run = sandbox.run(app_state_dirs=f"{first}:{second}")

        for path in (first, second):
            assert f"-path {path} -prune -o" in run.find_args, run.find_args
        assert str(elsewhere) in run.visited, run.visited
        assert str(kept) not in run.visited, "the sweep walked into an app state dir"

    def test_without_the_list_the_sweep_would_reach_it(self, sandbox: Sandbox):
        """Non-vacuity for the prune above."""
        first = sandbox.app_state_mount(gid=3000, service="knob-demo")
        kept = first / "state.json"
        kept.write_text("{}")

        run = sandbox.run()

        assert str(kept) in run.visited, run.visited


class TestTheIdentityStepShape:
    """Where the step sits is part of what it guarantees."""

    def test_the_variables_are_read_with_a_default(self, text: str):
        """``set -eu``: a bare ``$OSPREY_CONTROL_IDENTITY`` on a container
        that sets none would abort the boot with no FATAL line at all."""
        code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
        for var in (IDENTITY_VAR, IDENTITY_MODULE_VAR):
            bare = [
                line
                for line in code
                if re.search(r"\$\{?" + var + r"\b(?!:-)", line) and "log " not in line
            ]
            assert not bare, f"{var} read without a default: {bare}"
            assert "${" + var + ":-}" in text, f"{var} is never read"

    def test_the_step_runs_after_the_join_and_before_the_hand_back(self, text: str):
        """After the join, so the renamed account inherits the mount groups
        this boot created; before the hand-back and the drop, because after
        ``exec gosu`` nothing runs and gosu has already read ``/etc/passwd``."""
        join = text.index("\n    join_mounted_groups")
        step = text.index("\n    apply_control_identity\n")
        hand_back = text.index("\n    hand_back_state_zone\n")
        drop = text.index('exec gosu osprey "$@"')
        assert join < step < hand_back < drop

    def test_the_step_is_not_softened_into_a_warning(self, text: str):
        """Fail closed: the call carries no ``|| log`` that would let a failed
        rewrite start the container as ``osprey``."""
        call = re.search(r"^\s*apply_control_identity\b(.*)$", text[text.index("main() {") :], re.M)
        assert call is not None
        assert "||" not in call.group(1), call.group(0)

    def test_the_module_is_run_against_uid_1000(self, text: str):
        body = _identity_body(text)
        assert '"$PYTHON" "$_ci_module" apply --uid 1000 --name "$_ci_name"' in body

    def test_the_rewrite_cannot_reach_the_commands_streams(self, text: str):
        """stdin closed and stdout folded into stderr: the command's stdout is
        the command's own, and a module that read stdin would eat it."""
        body = _identity_body(text)
        call = next(line for line in body.splitlines() if " apply --uid" in line)
        assert "< /dev/null" in call, call
        assert ">&2" in call, call

    def test_the_osprey_account_is_kept(self, text: str):
        """Every by-name step still names ``osprey``: the module keeps that
        line, so the drop and the probes do not change."""
        assert _EXEC_FORM.search(text)

    def test_the_non_root_check_precedes_the_exec(self, text: str):
        branch = _non_root_branch(text)
        assert "${" + IDENTITY_VAR + ":-}" in branch
        assert "control_identity_failed" in branch
        assert "non-root-start" in branch

    def test_one_helper_splits_person_from_service(self, text: str):
        """Every failure path goes through ``control_identity_failed``: an
        ``osprey-*`` name exports the skip, anything else dies."""
        helper = text[text.index("control_identity_failed() {") :]
        helper = helper[: helper.index("\n}\n")]
        assert "osprey-*)" in helper
        assert f"export {IDENTITY_SKIPPED_VAR}" in helper
        assert "die " in helper

    def test_the_stdout_contract_states_both_answers(self, text: str):
        contract = text[text.index("# ── logging") : text.index("log() {")]
        assert "`osprey`" in contract
        assert IDENTITY_VAR in contract


class TestTheIdentityOnARootStart:
    """Root start: the rewrite runs. When it cannot, a person identity does not
    start and a service identity warns and runs as ``osprey``."""

    def test_no_identity_runs_no_module(self, sandbox: Sandbox):
        """Unset is the default for every card that names no identity, and
        it must leave the boot exactly as it was."""
        run = sandbox.run()

        assert run.returncode == 0, run.stderr
        assert run.apply_calls == []
        assert "apply" not in run.order
        assert run.skipped == UNSET

    def test_an_empty_identity_runs_no_module(self, sandbox: Sandbox):
        run = sandbox.run(identity="")

        assert run.returncode == 0, run.stderr
        assert run.apply_calls == []
        assert run.order[-3:] == ["gosu", "osprey", "cmd"], run.order

    @pytest.mark.parametrize("identity", ["alice", "osprey-dispatch-1"])
    def test_the_identity_is_applied_to_uid_1000(self, sandbox: Sandbox, identity: str):
        run = sandbox.run(identity=identity)

        assert run.returncode == 0, run.stderr
        module = sandbox.identity_module("present")
        assert run.apply_calls == [f"{module} apply --uid 1000 --name {identity}"]
        assert f"control identity: uid 1000 is '{identity}'" in run.stderr
        assert run.skipped == UNSET

    def test_the_rewrite_follows_the_join_and_precedes_the_hand_back(self, sandbox: Sandbox):
        spool = sandbox.spool_mount(gid=3000)

        run = sandbox.run(identity="alice", spool_dir=spool)

        assert run.returncode == 0, run.stderr
        order = run.order
        assert order.index("python") < order.index("usermod") < order.index("apply"), order
        assert order.index("apply") < order.index("chown") < order.index("gosu"), order
        assert order[-1] == "cmd", order

    @pytest.mark.parametrize("identity", ["alice"])
    def test_a_failed_rewrite_is_fatal_for_a_person(self, sandbox: Sandbox, identity: str):
        run = sandbox.run(identity=identity, apply_rc=1)

        assert run.returncode != 0
        assert "FATAL" in run.stderr and identity in run.stderr, run.stderr
        assert "gosu" not in run.order and "cmd" not in run.order, run.order

    @pytest.mark.parametrize("identity", ["alice"])
    def test_a_missing_module_is_fatal_for_a_person(self, sandbox: Sandbox, identity: str):
        run = sandbox.run(identity=identity, module="absent")

        assert run.returncode != 0
        assert "FATAL" in run.stderr and "missing or unreadable" in run.stderr, run.stderr
        assert run.apply_calls == []
        assert "cmd" not in run.order, run.order

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
    @pytest.mark.parametrize("identity", ["alice"])
    def test_an_unreadable_module_is_fatal_for_a_person(self, sandbox: Sandbox, identity: str):
        run = sandbox.run(identity=identity, module="unreadable")

        assert run.returncode != 0
        assert "missing or unreadable" in run.stderr, run.stderr
        assert run.apply_calls == []
        assert "cmd" not in run.order, run.order

    @pytest.mark.parametrize("identity", ["alice"])
    def test_an_unset_module_variable_is_fatal_for_a_person(self, sandbox: Sandbox, identity: str):
        """Said with a FATAL line, not the shell's own ``parameter not set``."""
        run = sandbox.run(identity=identity, module=None)

        assert run.returncode != 0
        assert f"FATAL: {IDENTITY_VAR} is '{identity}' but {IDENTITY_MODULE_VAR}" in run.stderr
        assert "cmd" not in run.order, run.order

    @pytest.mark.parametrize("identity", ["alice"])
    def test_a_missing_python_is_fatal_for_a_person(self, sandbox: Sandbox, identity: str):
        """Maintenance fails open without an interpreter; the identity does
        not, because the alternative is acting as ``osprey``."""
        run = sandbox.run(identity=identity, with_python=False)

        assert run.returncode != 0
        assert "FATAL" in run.stderr and "interpreter" in run.stderr, run.stderr
        assert "cmd" not in run.order, run.order

    @pytest.mark.parametrize(
        "failure",
        [
            {"apply_rc": 1},
            {"module": "absent"},
            {"module": None},
            {"with_python": False},
        ],
        ids=["failed-rewrite", "missing-module", "unset-module-variable", "missing-python"],
    )
    def test_a_service_identity_warns_and_runs_when_it_cannot_apply(
        self, sandbox: Sandbox, failure: dict
    ):
        """A service name labels a shared writer in the put-log and guards
        nothing, so a container that cannot carry it still starts."""
        run = sandbox.run(identity="osprey-dispatch-1", **failure)

        assert run.returncode == 0, run.stderr
        assert "FATAL" not in run.stderr, run.stderr
        assert any("osprey-dispatch-1" in line for line in _warnings(run)), run.stderr
        assert run.order[-3:] == ["gosu", "osprey", "cmd"], run.order
        assert run.skipped == "apply-failed"
        assert "control identity: uid 1000 is" not in run.stderr

    def test_without_an_identity_a_missing_python_still_boots(self, sandbox: Sandbox):
        run = sandbox.run(with_python=False)

        assert run.returncode == 0, run.stderr
        assert run.order[-3:] == ["gosu", "osprey", "cmd"], run.order


class TestTheIdentityOnANonRootStart:
    """``--user``: no rewrite is possible, so the identity decides the boot."""

    def test_a_person_identity_refuses_to_start(self, sandbox: Sandbox):
        """A card configured as alice never silently writes as uid 1000."""
        run = sandbox.run(uid=1000, identity="alice")

        assert run.returncode != 0
        assert "FATAL" in run.stderr and "'alice'" in run.stderr, run.stderr
        assert run.order == [], run.order

    def test_a_service_identity_warns_and_runs(self, sandbox: Sandbox):
        run = sandbox.run(uid=1000, identity="osprey-dispatch-1")

        assert run.returncode == 0, run.stderr
        assert run.order == ["cmd"], run.order
        assert any("osprey-dispatch-1" in line for line in _warnings(run)), run.stderr

    def test_a_service_identity_exports_the_skip_for_health(self, sandbox: Sandbox):
        run = sandbox.run(uid=1000, identity="osprey-bluesky")

        assert run.skipped == "non-root-start"

    def test_no_identity_leaves_the_branch_as_it_was(self, sandbox: Sandbox):
        run = sandbox.run(uid=1000)

        assert run.returncode == 0, run.stderr
        assert run.order == ["cmd"], run.order
        assert run.skipped == UNSET
        assert "FATAL" not in run.stderr

    def test_an_empty_identity_is_no_identity(self, sandbox: Sandbox):
        run = sandbox.run(uid=1000, identity="")

        assert run.returncode == 0, run.stderr
        assert run.order == ["cmd"], run.order
        assert run.skipped == UNSET

    def test_the_module_is_never_run(self, sandbox: Sandbox):
        """Not even for a service identity: the rewrite needs root."""
        run = sandbox.run(uid=1000, identity="osprey-dispatch-1")

        assert run.apply_calls == []


def _admits(name: str, *, allow_service: bool) -> bool:
    try:
        validate_identity(name, allow_service=allow_service)
    except ValueError:
        return False
    return True


#: One name per class the two predicates could split on.
_IDENTITY_NAMES = [
    "alice",
    "j.doe",
    "_svc",
    "osprey-sidecar",
    "osprey-dispatch-worker-1",
    "osprey-",
    "osprey.x",
    "osprey",
    "root",
    "daemon",
    "osprey-Upper",
    "osprey-a$b",
    "osprey-" + "a" * 26,
]

_ADMITTED = [n for n in _IDENTITY_NAMES if _admits(n, allow_service=True)]
_REFUSED_SERVICE_SHAPED = [
    n for n in _IDENTITY_NAMES if n.startswith("osprey-") and not _admits(n, allow_service=True)
]


class TestTheServiceRuleIsOneRule:
    """The shell restates the module's service predicate because it decides exactly
    when the module cannot run; this pins the two as one rule."""

    @pytest.mark.parametrize("name", _ADMITTED)
    def test_the_shell_warns_exactly_on_the_modules_service_names(
        self, sandbox: Sandbox, name: str
    ):
        service = not _admits(name, allow_service=False)
        run = sandbox.run(identity=name, with_python=False)

        assert (run.returncode == 0 and run.skipped == "apply-failed") == service, run.stderr

    @pytest.mark.parametrize("name", _REFUSED_SERVICE_SHAPED)
    def test_a_service_shaped_name_the_module_refuses_runs_as_osprey(
        self, sandbox: Sandbox, name: str
    ):
        run = sandbox.run(identity=name, apply_rc=1)

        assert run.returncode == 0, run.stderr
        assert run.skipped == "apply-failed"
        assert run.order[-3:] == ["gosu", "osprey", "cmd"], run.order
        assert "control identity: uid 1000 is" not in run.stderr, run.stderr
