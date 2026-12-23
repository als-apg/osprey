#!/bin/sh
#
# OSPREY container entrypoint.
#
# Six steps, in this order and no other:
#
#   1. Regen      Re-render the Claude Code artifacts that config.yml drives,
#                 and only those that have actually drifted.
#   1b. Own text  Point the link CLAUDE.md imports at the signed-in login's
#                 own text, when the render holds one.
#   2. Seed       Write Claude Code's missing first-run state (onboarding,
#                 workspace trust, key approval) so the first session opens on
#                 the control-room prompt instead of the CLI's own setup — and
#                 so the render's permissions.allow list, which Claude Code
#                 holds until the folder is trusted, applies from the start.
#   3. Join+probe Give this image an /etc/group entry for the group that owns
#                 each bind-mounted directory the render named, and add
#                 `osprey` to it — because `gosu` re-derives the dropped
#                 process's supplementary groups from that file and discards
#                 whatever the runtime granted the initial process — then ask
#                 each of those directories, as `osprey`, for the access the
#                 render named it for. Membership is the mechanism; access is
#                 the property, and the probe is what tells the two apart.
#   3b. Identity  When OSPREY_CONTROL_IDENTITY names who this container acts
#                 as, give uid 1000 that name in /etc/passwd (and in every
#                 /etc/group line that lists `osprey`), above the `osprey`
#                 line, which stays — so `id osprey`, `gosu osprey` and every
#                 other by-name step keep working. After the join, so the
#                 identity inherits the mount groups created on this boot.
#   4. Hand back  Return the state zone to the `osprey` user, because steps 1
#                 and 2 wrote into it as root, and the transcripts mount's root
#                 when a fresh volume left it root-owned.
#   5. Drop       Hand the container's real command to the unprivileged
#                 `osprey` user and get out of the way.
#
# The ordering is the point. Step 1 writes into the render, which this
# image makes root-owned so that nothing the agent can reach may rewrite the
# files that decide what the agent is allowed to do. Only root can perform
# it, and only before the server starts — so it happens here, once, and the
# process that serves requests never has the privilege to repeat it. A
# container started with `--user osprey` skips every maintenance step and says so,
# rather than failing halfway through a partial write.
#
# Both maintenance steps fail open: a regen or seed that raises is reported and
# the container still starts. A container that will not boot because an artifact
# could not be re-rendered is strictly worse than one running slightly stale
# artifacts and saying so in its logs. The privilege drop is the opposite —
# a missing `gosu` is fatal, because continuing would run the agent as root,
# which is the one outcome this entrypoint exists to prevent.
#
# The identity step is fail-closed for a person identity: a card configured
# as that person that would run as `osprey` instead writes under the wrong
# name, so a missing interpreter, an unreadable module, a failed rewrite or a
# `--user` start refuses to start. An `osprey-*` service identity only names a
# shared writer in the put-log, so on any of those it warns, exports
# OSPREY_CONTROL_IDENTITY_SKIPPED=<reason> for /health to report, and runs the
# command under the account it has.
#
# POSIX sh on purpose — this runs as PID 1 in a slim image and has no bash.
set -eu

# ── configuration ────────────────────────────────────────────────────────────

# The render this entrypoint maintains is the directory the script sits in:
# `osprey build` emits it beside config.yml and .claude/, and the image copies
# the deployment repo in verbatim. Deriving the path from $0 rather than baking
# one in means the same script is correct at any /app/<name>, and there is no
# second place that has to be kept in step with the Dockerfile's COPY target.
RENDER_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)

# The durable state zone, one level up from the render: the render is
# `<repo>/build` and `var/` is its sibling, which is how every runtime reader
# resolves it (utils.workspace.repo_root_for_config). The image chowns this
# whole tree to `osprey` at build time; the hand-back below restores that after
# root has written into it.
STATE_DIR=$(dirname -- "$RENDER_DIR")/var

# The interpreter that runs the maintenance step and the control-identity
# module. The image installs osprey
# into its system Python (/usr/local/bin/python in the python:*-slim base), not
# into the render's .venv — a container render has none.
PYTHON="${OSPREY_ENTRYPOINT_PYTHON:-python}"

# ── logging ──────────────────────────────────────────────────────────────────
# Every diagnostic goes to stderr, without exception. This entrypoint runs in
# front of whatever command the image was given, and that command's stdout is
# its own: `docker run <image> whoami` must print `osprey` and nothing else —
# or the identity, when OSPREY_CONTROL_IDENTITY names one —
# and anything that reads a container command's output — a probe, a version
# query, a JSON payload — breaks the moment a progress line is prepended to it.
# stderr keeps the diagnostics visible in `docker logs`, which interleaves both
# streams, while leaving the command's stdout untouched.

log() {
    printf '%s [osprey-entrypoint] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

die() {
    log "FATAL: $*"
    exit 1
}

# ── startup maintenance ──────────────────────────────────────────────────────
# Regen and seed are Python-side operations on framework internals, so they
# run in one interpreter rather than two: importing osprey is the expensive part
# and doing it twice would add seconds to every container start for nothing.
# Each step carries its own try/except — including its import — so a step that
# cannot even load does not take the other down with it.

run_maintenance() {
    "$PYTHON" - "$RENDER_DIR" <<'PY'
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

render_dir = Path(sys.argv[1])


def log(message):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{stamp} [osprey-entrypoint] {message}", file=sys.stderr, flush=True)


# 1. Drift regen. A dry run decides whether anything is re-rendered at all, so
#    a container whose config.yml has not changed rewrites no artifact and does
#    not disturb settings.json's mtime — the signal the SessionStart drift hook
#    reads. regen_if_drift keeps that contract, including the in-sync utime
#    stamp; calling regenerate_claude_code directly would not.
try:
    from osprey.cli.templates.manager import TemplateManager

    changed = TemplateManager().regen_if_drift(render_dir)
    if changed:
        log(f"regenerated {len(changed)} stale Claude Code artifact(s): {', '.join(changed)}")
    else:
        log("Claude Code artifacts are in sync with config.yml")
except Exception as exc:  # noqa: BLE001 — never block the container on regen
    log(f"WARNING: Claude Code artifact regen failed ({exc!r}); continuing with what is on disk")

# 1b. Own text. The render holds the own text of every person whose card runs
#     it; CLAUDE.md imports one link, built pointing at an empty file. Point it
#     at this container's login's text, after the regen, which may write it
#     back. A login with no text of its own reads nothing.
try:
    from osprey.cli.templates.person_text import point_person_text

    own = point_person_text(render_dir, os.environ.get("OSPREY_TERMINAL_USER"))
    log(f"own text: {own}" if own else "own text: none")
except Exception as exc:  # noqa: BLE001 — never block the container on the link
    log(f"WARNING: own-text link failed ({exc!r}); the session reads no own text")

# 2. First-run state seed. A fresh claude-config volume is a brand-new
#     machine to Claude Code, and its interactive first session would open on
#     the CLI's own onboarding, the workspace-trust dialog, and (under a
#     raw-key provider) a key-approval prompt — questions the render already
#     answered. Trust is the load-bearing one: the rendered permissions.allow
#     list is held until the folder is trusted. Merge-only: a returning
#     operator's volume keeps every choice they made, and a file that does not
#     parse is left alone. Ownership goes to `osprey` — this phase runs as
#     root, and the volume is the dropped user's to rewrite (the state-zone
#     hand-back below covers var/, not $CLAUDE_CONFIG_DIR, so the seed hands
#     back its own writes).
try:
    from osprey.agent_runner.claude_state import seed_claude_state

    seeded = seed_claude_state(render_dir, owner_user="osprey")
    if seeded:
        log(f"seeded Claude Code first-run state: {'; '.join(seeded)}")
    else:
        log("Claude Code first-run state already in place")
except Exception as exc:  # noqa: BLE001 — never block the container on the seed
    log(f"WARNING: first-run state seed failed ({exc!r}); the first session will show the setup prompts")
PY
}

# ── mounted-group membership ─────────────────────────────────────────────────
# `gosu` re-derives the dropped process's supplementary groups from this
# image's /etc/group. A group the RUNTIME granted — compose's `group_add:` —
# reaches the container's initial (root) process and is discarded at the drop,
# so it grants the process that actually serves requests nothing here. What
# `group_add:` still covers is every topology where that drop never happens:
# a container started with `--user`, which takes main()'s non-root branch and
# execs the command directly, so the runtime's grant is the serving process's
# only membership — and any image that runs no entrypoint of ours at all. This
# step is the grant that survives `gosu` in framework-built images started the
# normal way. The two mechanisms cover different processes; neither replaces
# the other.
#
# What needs it: the spool subdir and the facility bundle are BIND MOUNTS owned
# by a host group (setgid 2770, the group inherited from the host and never
# invented). The dropped process reaches them through MEMBERSHIP, not
# ownership — which is the whole reason the ownership sweep below leaves the
# spool mount alone. So the group has to exist in /etc/group and `osprey` has
# to be in it before the drop, and this is the only place that can be true.
#
# Which directories: exactly the ones the render NAMED, never guessed. This
# script is POSIX sh and reads no config; each service's compose
# `environment:` carries OSPREY_SPOOL_DIR and OSPREY_STATE_DIR (its own spool
# and state subdirs) and, where
# they are mounted, OSPREY_FACILITY_BUNDLE_DIR (the knowledge bundle),
# OSPREY_ARIEL_MIRROR_DIR (the ARIEL qmd mirror this container's own exporter
# writes), OSPREY_SIMULATOR_LOG_DIR (the simulator's model logs),
# OSPREY_GUARDED_RUN_DIR (guarded runs' locks), OSPREY_CANOPY_VALUE_SETS_DIR
# (the screen viewer's saved value sets), OSPREY_WRITE_REQUESTS_DIR
# (programs' write-authorization requests, read-only) and
# OSPREY_WRITE_LEDGER_VIEW_DIR (the programs' write ledger, read-only).
# Iterating what
# those name and skipping any that is unset or not a
# directory is what lets one script serve a web terminal, a dispatch worker
# with no bundle mount, and a bare `docker run` with none, without a single
# special case.
#
# The gid is STATted off the mounted directory rather than passed in as env: a
# gid chosen at render time is the host's gid THEN, while the mount's is the
# only one that is true at start — and there is no second place to keep in step.

#: The gids joined so far this run. The spool subdir and the bundle commonly
#: share a group, and joining it twice is noise at best.
JOINED_GIDS=''

#: Where the kernel reports how this container's uids map onto its parent
#: namespace. One line, `0 0 4294967295`, is the identity: container root is
#: the host's root. Anything else is a user namespace of the container's own.
UID_MAP=/proc/self/uid_map

#: Where the kernel reports whether SELinux is enforcing: `1` when it is. A
#: runtime may mask selinuxfs inside the container, so its absence says nothing.
SELINUX_ENFORCE=/sys/fs/selinux/enforce

#: Where the kernel reports this process's security context. Under SELinux it
#: is a `user:role:type:level` label; unconfined it is a bare word.
PROC_ATTR=/proc/self/attr/current

# Whether this container's root is an unprivileged host user rather than the
# host's root — the rootless shape (rootless podman, rootless docker), where
# the invoking user maps to uid/gid 0 inside and everything that user owns on
# the host presents as root-owned in here.
#
# Read off the uid map rather than guessed from the runtime, because the map
# is the one thing the kernel states about it: a rootful daemon with an
# ownership remap (Docker Desktop's file sharing) runs its containers under
# the identity map and is NOT this case. A container with no readable map —
# a non-Linux test host, a kernel without user namespaces — is not this case
# either: the answer that grants nothing is the safe default.
container_root_is_host_user() {
    [ -r "$UID_MAP" ] || return 1
    _mapped=0
    while read -r _inside _outside _count; do
        [ -n "$_inside" ] || continue
        _mapped=1
        if [ "$_inside" = 0 ] && [ "$_outside" = 0 ] && [ "$_count" = 4294967295 ]; then
            return 1
        fi
    done < "$UID_MAP"
    [ "$_mapped" = 1 ]
}

join_mounted_group() {
    _var=$1
    _dir=$2

    # Unset is an ordinary topology, not an error: a dispatch worker mounts no
    # bundle, a bare `docker run` mounts neither. A variable that NAMES a path
    # this container does not have is worth one line, because that is the shape
    # a mistyped or dropped bind takes — but it is still not fatal.
    [ -n "$_dir" ] || return 0
    if [ ! -d "$_dir" ]; then
        log "$_var=$_dir is not a directory in this container; no group to join"
        return 0
    fi

    if ! _gid=$(stat -c '%g' "$_dir" 2> /dev/null); then
        _gid=''
    fi
    case "$_gid" in
        '' | *[!0-9]*)
            log "WARNING: could not read the owning group of $_var=$_dir;"
            log "         the osprey user may be unable to reach it after the drop."
            return 0
            ;;
    esac

    # This helper is mode-blind, so its warnings name REACH and never write:
    # the group is what a bind is shared through whichever way it is used, and
    # the read-only control-state tree arrives here on the same footing as the
    # directories this container writes. A line telling an operator that writes
    # will fail names a consequence that mount never has, and sends them looking
    # for a writer that does not exist. Which of the two a given mount needs is
    # `probe_mounted_dir`'s question, because the mode is told to it and not to
    # this function.

    # Refuse the root group and the system range, loudly and without failing
    # the boot. Joining a gid below 100 would hand the agent's user the root
    # group — or a system group like `disk` or `shadow` — on the strength of a
    # mount's metadata alone, so a mount that presents one degrades to
    # non-group access instead: the container still starts, the writes fail
    # visibly, and nobody's privileges grew.
    #
    # This is a PRIVILEGE floor, not a remap detector. An ownership remap
    # (Docker Desktop's file sharing does this) is one common way a bind comes
    # to look root-owned inside the container, and the warning says so because
    # that is the fix the operator needs — but a remap surfaces just as often
    # ABOVE the floor, as nobody/nogroup (65534) or the 32-bit overflow gid,
    # and those pass this branch. They are caught one level down instead:
    # `groupadd` refuses a gid over GID_MAX and the join warns, which is why
    # that warning names the case too.
    #
    # The one gid the floor lets through, and only in one shape: gid 0 in a
    # ROOTLESS container. There the invoking host user IS container root, so
    # a directory that user owns and deliberately provisioned (setgid 2770,
    # the host user's own group) presents as gid 0 in here — exactly what the
    # floor was written to reject, for a reason that does not hold: joining
    # gid 0 hands `osprey` the host user's own group, which is what the setgid
    # design meant all along, and no host privilege grows because the
    # container never had any. The system range (1-99) stays refused — no
    # mount the render names is owned by `disk` or `shadow` on any host.
    #
    # The seen-gid check comes first: in a rootless container every bind the
    # host user provisioned presents as gid 0, and the rootless fact is said
    # once, in the join line, rather than once per bind. A refused gid is never
    # recorded as joined, so a refusal still warns for every variable.
    for _seen in $JOINED_GIDS; do
        if [ "$_seen" = "$_gid" ]; then
            return 0
        fi
    done

    _why=''
    if [ "$_gid" -eq 0 ] && container_root_is_host_user; then
        _why=": the host user's group in this rootless container"
    elif [ "$_gid" -lt 100 ]; then
        log "WARNING: $_var=$_dir is owned by gid $_gid — the root group or a system"
        log "         group. REFUSING to add osprey to it. A bind mount that looks"
        log "         root-owned inside the container usually means the host's"
        log "         ownership was remapped (Docker Desktop does this), not that"
        log "         gid $_gid is the group the deployment meant to share. Access to"
        log "         that path will fail after the privilege drop; fix the host"
        log "         directory's group rather than granting this one."
        return 0
    fi

    # An /etc/group entry for the gid, under whatever name it already has:
    # `gosu` carries gids, and the name exists only because /etc/group has a
    # column for one. `getent` is the lookup because this image resolves groups
    # from files alone, which is the same file gosu itself parses.
    if _entry=$(getent group "$_gid" 2> /dev/null) && [ -n "$_entry" ]; then
        _group=${_entry%%:*}
        # A line whose name column is empty would reach usermod as
        # `--groups ""`, and the failure below would read as a usermod bug
        # rather than as the corrupt group file it is.
        if [ -z "$_group" ]; then
            log "WARNING: /etc/group has a malformed entry for gid $_gid ($_var=$_dir);"
            log "         the osprey user will not be able to reach that mount."
            return 0
        fi
    else
        # groupadd/usermod, matching the Dockerfile's groupadd/useradd — the
        # `passwd` tools are in the base image; `adduser` need not be.
        _group="osprey-mount-$_gid"
        if ! groupadd --gid "$_gid" "$_group" > /dev/null 2>&1; then
            log "WARNING: no group for gid $_gid and could not create one ($_var=$_dir);"
            log "         the osprey user will not be able to reach that mount. A gid"
            log "         above GID_MAX (65534 = nobody/nogroup, or 4294967295) is"
            log "         refused by groupadd and means the mount's ownership was"
            log "         remapped, not that a group is missing."
            return 0
        fi
    fi

    # Idempotent by construction: `--append` re-adds an existing member without
    # complaint, so a restarted container repeats this step harmlessly.
    if usermod --append --groups "$_group" osprey > /dev/null 2>&1; then
        # Recorded only now that the membership exists, so a second directory
        # sharing this gid is skipped as "already joined" only when there is
        # something to skip — a failed join must not silence the next one.
        JOINED_GIDS="$JOINED_GIDS $_gid"

        # What this line claims is exactly what happened — a membership, and
        # nothing about access. Whether the directory can actually be read or
        # written is a different question, asked once per VARIABLE by
        # `probe_mounted_dir` below rather than once per gid here: the seen-gid
        # return above skips every later directory sharing this gid, so a probe
        # placed in this branch would never run for the second bind of a pair
        # that shares one group — which is every deployment.
        log "joined osprey to group $_group (gid $_gid$_why) for $_var=$_dir"
    else
        log "WARNING: could not add osprey to group $_group (gid $_gid) for $_var;"
        log "         it will not be able to reach $_dir after the privilege drop."
    fi
}

# The SELinux line a failed access probe appends, printed only when this
# container can see that SELinux confines it. A readable enforce file decides:
# `1` names SELinux, anything else names nothing. The process label speaks only
# when that file is masked (absent or unreadable), and only for a confining
# container type: a privileged (`spc_t`) or unconfined process is not confined
# by SELinux. The hint is a cause to check, not a diagnosis: the probe's outcome and exit code never depend on it. Every
# read sits inside an `if`, so an unreadable or empty file cannot abort the
# boot under `set -e`. Both files end without a newline (selinuxfs writes
# none, the attribute ends in a NUL), so a `read` that hits end-of-file still
# keeps the value it read. Its own `_sx_` names, for the probe's reason.
log_selinux_hint() {
    _sx_lead=''
    _sx_v=''
    if [ -r "$SELINUX_ENFORCE" ]; then
        if { read -r _sx_v < "$SELINUX_ENFORCE" || [ -n "$_sx_v" ]; } \
            && [ "$_sx_v" = 1 ]; then
            _sx_lead='SELinux is enforcing'
        fi
    elif [ -r "$PROC_ATTR" ] \
        && { read -r _sx_v < "$PROC_ATTR" || [ -n "$_sx_v" ]; }; then
        case "$_sx_v" in
            *:*:container_runtime_t:*) ;;
            *:*:container_t:*|*:*:container_*_t:*) _sx_lead='SELinux labels this container' ;;
        esac
    fi
    [ -n "$_sx_lead" ] || return 0
    log "         $_sx_lead: the host directory needs the container_file_t type"
    log "         (check with ls -Zd <dir> on the host); ausearch -m avc -ts recent on the host"
    log "         names the denial."
}

# ── access probe ────────────────────────────────────────────────────
# Membership is the mechanism; access is the property the deployment actually
# depends on, and the two are not the same thing — a 2700 directory, a
# read-only bind and an id-mapped mount all accept the usermod above and still
# refuse the access. So ask the real question, as the user that will be asking
# it after the drop: `gosu` is already known present (main() dies without it)
# and re-derives its groups from /etc/group, so it sees a membership granted a
# moment ago.
#
# Deliberately OUTSIDE the join, and run for every variable the render names
# whether that variable's join happened, was skipped or failed, because
# membership answers neither half of the question:
#
#   * the join returns early for a gid it has already joined, and a pair of
#     binds carved out of one host tree shares that tree's gid — a probe
#     inside the join would never run for the second of them;
#   * a directory can be reachable with no join at all (already owned by
#     `osprey`, or world-readable), so a REFUSED join with a passing probe is
#     not a failure and must not be reported as one.
#
# Fail-open like every other arm here: the container boots either way, but its
# log says which of the two it is rather than asserting a capability it never
# tested. Its own parameter names, because a future edit that moves a call
# back inside the join must not silently clobber the join's `_var`/`_dir`.
probe_mounted_dir() {
    _probe_var=$1
    _probe_dir=$2
    # Defaulted, so that a call site passing too few arguments lands in the
    # unknown-mode arm below rather than aborting the whole entrypoint under
    # `set -u` — an omitted mode and a misspelled one are the same mistake and
    # earn the same log line, not a container that never starts.
    _probe_mode=${3:-}

    # The two ordinary topologies the join skips, which it has already spoken
    # for one line above: a variable this deployment does not set, and one
    # naming a path this container does not have. Neither earns a second line.
    [ -n "$_probe_dir" ] || return 0
    [ -d "$_probe_dir" ] || return 0

    case "$_probe_mode" in
        read)
            # Both bits, because either alone is useless: `-r` without `-x`
            # lists a directory that cannot be descended, and `-x` without
            # `-r` opens paths inside one whose names cannot be enumerated. A
            # reader of a 2770 tree needs both, and gets neither without the
            # group.
            if gosu osprey test -r "$_probe_dir" 2> /dev/null \
                && gosu osprey test -x "$_probe_dir" 2> /dev/null; then
                return 0
            fi
            log "WARNING: osprey cannot read/traverse $_probe_var=$_probe_dir; every owned"
            log "         write in this container will refuse control_context_unavailable."
            log "         A remapped host ownership (Docker Desktop's file sharing does"
            log "         this) is the usual cause, in either shape it reaches this"
            log "         container: gid 0, refused above as the root group, or the"
            log "         nobody/nogroup and 32-bit overflow gids, which pass that floor"
            log "         and are refused by groupadd instead. Fix the host directory's"
            log "         group and mode (2770) rather than granting this container more."
            log_selinux_hint
            ;;
        write)
            # Both bits, for the same reason the read arm checks two: creating
            # an entry in a directory needs `w` AND `x`, so a group-writable
            # directory that cannot be entered passes `-w` and refuses every
            # file the writers below this line create.
            if gosu osprey test -w "$_probe_dir" 2> /dev/null \
                && gosu osprey test -x "$_probe_dir" 2> /dev/null; then
                return 0
            fi
            log "WARNING: osprey cannot write/enter $_probe_var=$_probe_dir. Check the"
            log "         directory's permission bits (it has to be group-writable and"
            log "         group-executable, 2770) and that the bind is not read-only;"
            log "         writes to this path will fail after the privilege drop, and the"
            log "         writers below this line degrade to a log line rather than"
            log "         raising, so nothing else will say so. A"
            log "         remapped host ownership (Docker Desktop's file sharing does"
            log "         this) is one way a bind arrives unwritable: it reaches this"
            log "         container as gid 0, refused above as the root group, or as the"
            log "         nobody/nogroup and 32-bit overflow gids, which groupadd refuses."
            log_selinux_hint
            ;;
        *)
            # Unreachable from the dispatcher below, whose modes are literals.
            # Said out loud rather than silently skipped, because a probe that
            # checks nothing is indistinguishable in the log from one that
            # passed — which is the failure this whole helper exists to end.
            log "WARNING: probe_mounted_dir asked for an unknown mode '$_probe_mode' on"
            log "         $_probe_var=$_probe_dir; no access was checked."
            ;;
    esac

    return 0
}

# Join, then probe, one variable at a time. The probe is not conditional on
# the join: it decides by ACCESS, never by membership, which is what makes it
# correct for the read-only tree (no write to check, and a write probe there
# would report today's "records will be dropped" for a directory nothing in
# this container writes) and for the second bind of a shared-gid pair.
join_mounted_groups() {
    JOINED_GIDS=''

    join_mounted_group OSPREY_CONTROL_CONTEXT_DIR "${OSPREY_CONTROL_CONTEXT_DIR:-}"
    probe_mounted_dir OSPREY_CONTROL_CONTEXT_DIR "${OSPREY_CONTROL_CONTEXT_DIR:-}" write

    join_mounted_group OSPREY_CONTROL_CONTEXT_TREE "${OSPREY_CONTROL_CONTEXT_TREE:-}"
    probe_mounted_dir OSPREY_CONTROL_CONTEXT_TREE "${OSPREY_CONTROL_CONTEXT_TREE:-}" read

    join_mounted_group OSPREY_FACILITY_BUNDLE_DIR "${OSPREY_FACILITY_BUNDLE_DIR:-}"
    probe_mounted_dir OSPREY_FACILITY_BUNDLE_DIR "${OSPREY_FACILITY_BUNDLE_DIR:-}" write

    join_mounted_group OSPREY_ARIEL_MIRROR_DIR "${OSPREY_ARIEL_MIRROR_DIR:-}"
    probe_mounted_dir OSPREY_ARIEL_MIRROR_DIR "${OSPREY_ARIEL_MIRROR_DIR:-}" write

    join_mounted_group OSPREY_SIMULATOR_LOG_DIR "${OSPREY_SIMULATOR_LOG_DIR:-}"
    probe_mounted_dir OSPREY_SIMULATOR_LOG_DIR "${OSPREY_SIMULATOR_LOG_DIR:-}" write

    join_mounted_group OSPREY_GUARDED_RUN_DIR "${OSPREY_GUARDED_RUN_DIR:-}"
    probe_mounted_dir OSPREY_GUARDED_RUN_DIR "${OSPREY_GUARDED_RUN_DIR:-}" write

    join_mounted_group OSPREY_CANOPY_VALUE_SETS_DIR "${OSPREY_CANOPY_VALUE_SETS_DIR:-}"
    probe_mounted_dir OSPREY_CANOPY_VALUE_SETS_DIR "${OSPREY_CANOPY_VALUE_SETS_DIR:-}" write

    join_mounted_group OSPREY_WRITE_REQUESTS_DIR "${OSPREY_WRITE_REQUESTS_DIR:-}"
    probe_mounted_dir OSPREY_WRITE_REQUESTS_DIR "${OSPREY_WRITE_REQUESTS_DIR:-}" read

    join_mounted_group OSPREY_WRITE_LEDGER_VIEW_DIR "${OSPREY_WRITE_LEDGER_VIEW_DIR:-}"
    probe_mounted_dir OSPREY_WRITE_LEDGER_VIEW_DIR "${OSPREY_WRITE_LEDGER_VIEW_DIR:-}" read

    join_mounted_group OSPREY_AGENT_RECORD_SPOOL_ROOT "${OSPREY_AGENT_RECORD_SPOOL_ROOT:-}"
    probe_mounted_dir OSPREY_AGENT_RECORD_SPOOL_ROOT "${OSPREY_AGENT_RECORD_SPOOL_ROOT:-}" write

    join_mounted_group OSPREY_AGENT_RECORD_DIR "${OSPREY_AGENT_RECORD_DIR:-}"
    probe_mounted_dir OSPREY_AGENT_RECORD_DIR "${OSPREY_AGENT_RECORD_DIR:-}" write

    join_mounted_group OSPREY_AGENT_RECORD_ARCHIVE_DIR "${OSPREY_AGENT_RECORD_ARCHIVE_DIR:-}"
    probe_mounted_dir OSPREY_AGENT_RECORD_ARCHIVE_DIR "${OSPREY_AGENT_RECORD_ARCHIVE_DIR:-}" write

    join_mounted_group OSPREY_SPOOL_DIR "${OSPREY_SPOOL_DIR:-}"
    probe_mounted_dir OSPREY_SPOOL_DIR "${OSPREY_SPOOL_DIR:-}" write

    join_mounted_group OSPREY_STATE_DIR "${OSPREY_STATE_DIR:-}"
    probe_mounted_dir OSPREY_STATE_DIR "${OSPREY_STATE_DIR:-}" write

    # The settings-change request store: this login's own requests, which the
    # terminal writes, and the decisions on them, which it reads. Joined
    # through the per-login binds and never through the root, because the root
    # and its two side directories exist only as mount points in here and
    # carry no provisioned group. Both halves are named by the render; a
    # terminal missing either has no store to reach.
    _store_root="${OSPREY_SETTINGS_CHANGES_DIR:-}"
    _store_login="${OSPREY_TERMINAL_USER:-}"
    if [ -n "$_store_root" ] && [ -n "$_store_login" ]; then
        join_mounted_group OSPREY_SETTINGS_CHANGES_DIR "$_store_root/changes/$_store_login"
        probe_mounted_dir OSPREY_SETTINGS_CHANGES_DIR "$_store_root/changes/$_store_login" write
        join_mounted_group OSPREY_SETTINGS_CHANGES_DIR "$_store_root/decisions/$_store_login"
        probe_mounted_dir OSPREY_SETTINGS_CHANGES_DIR "$_store_root/decisions/$_store_login" read
    fi

    # An admin's own live-switch directory, bound read-only at the variable's
    # path: the terminal reads its switches there and never writes them. Warn
    # only: a store it cannot read is reported by the page, and the container
    # boots either way.
    join_mounted_group OSPREY_LIVE_SWITCHES_DIR "${OSPREY_LIVE_SWITCHES_DIR:-}"
    probe_mounted_dir OSPREY_LIVE_SWITCHES_DIR "${OSPREY_LIVE_SWITCHES_DIR:-}" read

    # An application container's declared state directories: one LIST,
    # colon-separated, each entry joined and probed under the list's name.
    # Split by parameter expansion rather than IFS, so neither the helpers'
    # own reads nor a glob character in a path see a changed shell.
    _app_rest="${OSPREY_APP_STATE_DIRS:-}"
    while [ -n "$_app_rest" ]; do
        _app_dir=${_app_rest%%:*}
        case "$_app_rest" in
            *:*) _app_rest=${_app_rest#*:} ;;
            *) _app_rest='' ;;
        esac
        join_mounted_group OSPREY_APP_STATE_DIRS "$_app_dir"
        probe_mounted_dir OSPREY_APP_STATE_DIRS "$_app_dir" write
    done
}

# ── state-zone hand-back ─────────────────────────────────────────────────────
# Hand the state zone back before dropping. Both maintenance steps run as root
# and both may WRITE into `var/`, and on a fresh deployment root is the first
# writer, so whatever it creates there is root-owned 0644. The server then runs
# as `osprey`, which could not write into a root-owned file or directory, and
# the steps that write there never raise — so every write after that would be
# dropped in silence.
#
# Scoped to the whole zone rather than that one file: `var/` is the agent
# user's tree by construction (the image chowns it wholesale), so root leaving
# it that way is the invariant. Any future root-run startup step that writes
# UNDER var/ inherits this; a step that writes the claude-config volume or
# $HOME would need its own hand-back, because neither is here.
#
# But only the paths that are actually wrong: `chown -R` would rewrite an
# operator's bind-mounted storage under var/ on every single start, and
# deliberate foreign ownership there is a choice, not damage. `find ! -user
# osprey` narrows it to what root left behind — with the caveat that it
# matches ALL foreign ownership, so any other deliberately foreign-owned path
# under var/ needs a prune of its own, exactly as the group-shared binds below
# have one. Fails open like the maintenance steps —
# a container that will not start is worse than one whose state needs a
# manual chown.
#
# TEN deliberate exceptions, pruned by name — every bind whose contents the
# dropped process reaches through GROUP MEMBERSHIP (the join above) and never
# through ownership, so there is nothing to hand back:
#
#   * OSPREY_CONTROL_CONTEXT_DIR  `var/agent_data/control_target/<owner>/`: the
#                                 one owner directory this container writes.
#   * OSPREY_CONTROL_CONTEXT_TREE the whole control-target tree, bound
#                                 READ-ONLY for the lane and dispatch readers.
#                                 A deployment binds it outside var/, so the
#                                 sweep does not reach it — but a chown across
#                                 a read-only bind fails with EROFS, and a
#                                 warning on every single start is not the way
#                                 to discover that one bound it under var/.
#   * OSPREY_SIMULATOR_LOG_DIR    `var/simulator/`: the model logs every
#                                 container serving the simulated facility
#                                 appends to, each under its own uid.
#   * OSPREY_GUARDED_RUN_DIR      `var/guarded_run/`: the per-target locks
#                                 every container running the agent takes,
#                                 each under its own uid.
#   * OSPREY_CANOPY_VALUE_SETS_DIR
#                                 `var/canopy_value_sets/`: the value sets a
#                                 screen saves, which every web terminal
#                                 reads and replaces, each under its own uid.
#   * OSPREY_AGENT_RECORD_SPOOL_ROOT
#                                 `var/spool/`: the spool every source appends
#                                 to under its own uid, and agent-record
#                                 ingests from and deletes.
#   * OSPREY_AGENT_RECORD_DIR     `var/agent_record/`: the embedded record
#                                 store agent-record writes.
#   * OSPREY_AGENT_RECORD_ARCHIVE_DIR
#                                 `var/archive/`: the lasting half of the audit
#                                 trail, which agent-record exports into and
#                                 the archive service copies into, each under
#                                 its own uid; the host reads and deletes it.
#   * OSPREY_SPOOL_DIR            `var/spool/<identity>/`: this container's own
#                                 spool, which agent-record ingests from and
#                                 deletes under its own uid.
#   * OSPREY_STATE_DIR            `var/state/<identity>/`: this container's own
#                                 state, which the host reads.
#   * OSPREY_APP_STATE_DIRS       `var/state/<identity>/<service>/`, a list: an
#                                 application container's declared state
#                                 directories, each pruned like the rest.
#
# Chowning any of them rewrites a host directory the operator owns and drops
# the setgid group that the whole shared-group design rests on; the next
# `osprey up` re-provisions the group, and the two trade the directory forever.
# Each prune covers its directory's contents too, which is the point — a file
# another uid wrote there stays that uid's.
#
# The facility bundle and the ARIEL mirror are group-shared in exactly the same
# way and are deliberately absent: neither lives under var/, so a prune for
# them would match nothing while reading like a working exclusion.
hand_back_state_zone() {
    [ -d "$STATE_DIR" ] || return 0

    # Positional parameters are function-local in POSIX sh, so this builds the
    # optional prune expression without touching main()'s "$@" (the command).
    # One clause per bind, and its own `_hb_` parameter name for the reason
    # `probe_mounted_dir` has its own: nothing here may quietly depend on what
    # the join above left in a shared variable.
    set --
    for _hb_dir in "${OSPREY_CONTROL_CONTEXT_DIR:-}" \
        "${OSPREY_CONTROL_CONTEXT_TREE:-}" "${OSPREY_SIMULATOR_LOG_DIR:-}" \
        "${OSPREY_GUARDED_RUN_DIR:-}" "${OSPREY_CANOPY_VALUE_SETS_DIR:-}" \
        "${OSPREY_AGENT_RECORD_SPOOL_ROOT:-}" \
        "${OSPREY_AGENT_RECORD_DIR:-}" "${OSPREY_AGENT_RECORD_ARCHIVE_DIR:-}" \
        "${OSPREY_SPOOL_DIR:-}" "${OSPREY_STATE_DIR:-}"; do
        # Unset is an ordinary topology — a dispatch worker writes no owner
        # directory, a bare `docker run` mounts none of them. A name that
        # points at a path this container does not have is the misconfigured
        # shape, and it gets no clause either: `-path` is an fnmatch PATTERN,
        # so a prune built from a missing path is dead weight in the predicate
        # that reads exactly like a working exclusion.
        [ -n "$_hb_dir" ] || continue
        [ -d "$_hb_dir" ] || continue
        set -- "$@" -path "$_hb_dir" -prune -o
    done
    _hb_rest="${OSPREY_APP_STATE_DIRS:-}"
    while [ -n "$_hb_rest" ]; do
        _hb_dir=${_hb_rest%%:*}
        case "$_hb_rest" in
            *:*) _hb_rest=${_hb_rest#*:} ;;
            *) _hb_rest='' ;;
        esac
        [ -n "$_hb_dir" ] || continue
        [ -d "$_hb_dir" ] || continue
        set -- "$@" -path "$_hb_dir" -prune -o
    done

    find "$STATE_DIR" "$@" ! -user osprey -exec chown osprey:osprey {} + 2> /dev/null \
        || log "WARNING: could not hand $STATE_DIR back to the osprey user; the app may be unable to write it"
}

# ── transcripts mount ────────────────────────────────────────────────────────
# Claude Code's transcripts live on a named volume of their own, nested at
# `<claude-config>/projects`: a terminal's over its claude-config volume, a
# dispatch worker's inside its workspace. A fresh named volume's root, and a
# mount-point directory the runtime had to create inside the parent, are
# root-owned, and the dropped `osprey` process could then write no transcript
# at all. Found by the mount table rather than by a variable, because only the
# terminal names its claude-config directory in the environment.
#
# The same rule as the state-zone hand-back above: only a path whose owner is
# wrong is touched, and only the mount root and its parent — never the
# transcripts below, which are the user's. Fails open for the same reason.
# The mount table is /proc/self/mountinfo unless one is passed as $1.
hand_back_transcript_mounts() {
    _tm_table="${1:-/proc/self/mountinfo}"
    [ -r "$_tm_table" ] || return 0
    # mountinfo's fifth field is the mount point.
    while read -r _ _ _ _ _tm_dir _; do
        case "$_tm_dir" in
            */claude-config/projects) ;;
            *) continue ;;
        esac
        for _tm_path in "$(dirname -- "$_tm_dir")" "$_tm_dir"; do
            find "$_tm_path" -maxdepth 0 ! -user osprey -exec chown osprey:osprey {} + 2> /dev/null \
                || log "WARNING: could not hand $_tm_path to the osprey user; no transcript can be written there"
        done
    done < "$_tm_table"
}

# ── control identity ─────────────────────────────────────────────────────────
# The staged module owns the passwd/group rewrite; this function only decides
# whether it must run and refuses to start when it cannot. Its stdin is closed
# and its stdout is sent to stderr, because the command's streams are the
# command's own.

apply_control_identity() {
    _ci_name="${OSPREY_CONTROL_IDENTITY:-}"
    [ -n "$_ci_name" ] || return 0
    _ci_module="${OSPREY_CONTROL_IDENTITY_MODULE:-}"

    [ -n "$_ci_module" ] \
        || control_identity_failed "OSPREY_CONTROL_IDENTITY is '$_ci_name' but OSPREY_CONTROL_IDENTITY_MODULE is not set" \
        || return 0
    command -v "$PYTHON" > /dev/null 2>&1 \
        || control_identity_failed "no '$PYTHON' interpreter on PATH to apply control identity '$_ci_name'" \
        || return 0
    [ -f "$_ci_module" ] && [ -r "$_ci_module" ] \
        || control_identity_failed "control identity module $_ci_module is missing or unreadable" \
        || return 0

    if ! "$PYTHON" "$_ci_module" apply --uid 1000 --name "$_ci_name" < /dev/null >&2; then
        control_identity_failed "could not apply control identity '$_ci_name' to uid 1000" \
            || return 0
    fi
    log "control identity: uid 1000 is '$_ci_name'"
}

# One answer for every way the identity step can fail. A person identity
# refuses to start: a card configured as that person must never act as
# `osprey`. An `osprey-*` service identity names a shared writer for the
# put-log and guards nothing, so it warns, exports
# OSPREY_CONTROL_IDENTITY_SKIPPED=<reason> for /health to report, and lets the
# container run under the account it has. Returns non-zero after a skip so the
# caller can stop, and never returns after a refusal.
control_identity_failed() {
    case "${OSPREY_CONTROL_IDENTITY:-}" in
        osprey-*)
            log "WARNING: $1; control identity '${OSPREY_CONTROL_IDENTITY:-}' not applied, continuing"
            OSPREY_CONTROL_IDENTITY_SKIPPED="${2:-apply-failed}"
            export OSPREY_CONTROL_IDENTITY_SKIPPED
            return 1
            ;;
    esac
    die "$1; refusing to start rather than act as 'osprey'"
}

# ── main ─────────────────────────────────────────────────────────────────────

main() {
    [ "$#" -gt 0 ] || die "no command to run; the image's CMD supplies one (e.g. osprey web ...)"

    log "starting: render $RENDER_DIR, command: $*"

    # Already unprivileged — someone ran the image with `--user`. No
    # maintenance step can write a root-owned render, and gosu cannot drop to a
    # user it is not root to become, so do the one useful thing left: run the
    # command. Loud, because the artifacts this would have refreshed are now
    # whatever the image happens to carry.
    if [ "$(id -u)" -ne 0 ]; then
        log "WARNING: running as uid $(id -u), not root; skipping the startup regen,"
        log "         first-run state seed, and running the command"
        log "         directly."
        log "         Derived artifacts will be whatever this image was built with."
        # The identity rewrite needs root too. A person identity refuses to
        # start, so a card configured as that person never silently acts as
        # whatever uid this is; an `osprey-*` service identity is a documented
        # non-root mode, so it runs and says so where /health can see it.
        if [ -n "${OSPREY_CONTROL_IDENTITY:-}" ]; then
            control_identity_failed \
                "control identity '${OSPREY_CONTROL_IDENTITY:-}' needs a root start to rewrite /etc/passwd, and this is uid $(id -u)" \
                non-root-start \
                || :
        fi
        exec "$@"
    fi

    # Checked before the maintenance step, not after: without gosu the only
    # ways out are running the agent as root or refusing to start, and refusing
    # to start is the answer. Say so before spending time on work whose only
    # consumer is the process that is not going to launch.
    command -v gosu > /dev/null 2>&1 \
        || die "gosu is not installed; refusing to start, because the alternative is running the agent as root"
    id osprey > /dev/null 2>&1 \
        || die "no 'osprey' user in this image; refusing to start rather than run the agent as root"

    if command -v "$PYTHON" > /dev/null 2>&1; then
        run_maintenance || log "WARNING: startup maintenance exited non-zero; continuing to the privilege drop"
    else
        log "WARNING: no '$PYTHON' interpreter on PATH; skipping the startup regen and first-run state seed"
    fi

    # Groups before the drop, because `gosu` reads /etc/group and not this
    # process's supplementary groups. Fails open like the maintenance steps,
    # and for the same reason: a mount whose group cannot be joined is a
    # container that logs a warning and cannot write one directory, while a
    # container that refuses to start over it cannot write anything at all.
    join_mounted_groups \
        || log "WARNING: the mounted-group step exited non-zero; continuing to the privilege drop"

    # Fail closed for a person, open for a service: see control_identity_failed.
    apply_control_identity

    hand_back_state_zone
    hand_back_transcript_mounts

    log "dropping privileges to the osprey user"
    exec gosu osprey "$@"
}

main "$@"
