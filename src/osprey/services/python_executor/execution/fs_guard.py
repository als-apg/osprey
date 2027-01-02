"""Renderer for the runtime filesystem guard emitted into executed scripts.

PURPOSE: One emitter, two callers, two postures. The visualization sandbox
(``mcp_server/workspace/execution/sandbox_executor.py``) needs an **allowlist**
— nothing is reachable unless a root says so. The python executor
(``services/python_executor/execution/wrapper.py``) needs a **denylist** —
everything is reachable except writes into the render zone and the profile
source set. Those are the same guard with the verdict inverted, so they are
rendered from the same function rather than maintained as two divergent
inline blocks.

Why *emitted source* and not an importable guard: the guard runs in a spawned
child that must not depend on osprey being importable there. Everything below
the ``render_fs_guard`` return is therefore self-contained text — it imports
only ``builtins``/``io``/``os``/``shutil``/``pathlib`` and closes over nothing
from the parent. Roots are baked in as repr'd string tuples, resolved *by the
caller*: the parent knows the project layout, the child must never re-derive
it (a child that resolved its own roots could be pointed at different ones by
the very code the guard is meant to contain).

Two postures, spelled precisely:

``default_deny=True`` (sandbox)
    Reads are allowed under ``bypass_prefixes`` (the Python environment) and
    under ``read_roots`` (the project tree and the interpreter's own
    directories — readable, refused writes).
    Reads *and* writes are allowed under ``permitted_roots``. Everything else
    raises ``PermissionError``. Where a read root and a permitted root both
    hold a path, the nearest one decides a write: a project below a writable
    cache directory stays read-only, and the workspace inside that project
    stays writable. A delete, rename or move of a path holding a read root
    raises too.

``default_deny=False`` (executor)
    Everything is allowed except a write landing inside ``protected_roots``,
    which raises ``PermissionError``. ``permitted_roots`` carves exceptions
    *out of* the protected set, which is how the wrapper keeps writing its own
    metadata and artifacts under a protected parent.

Both postures (protected paths)
    A write landing inside one of ``protected_paths``, or a delete, rename or
    move of a path holding one, raises ``PermissionError``. Checked after the
    secrets zone and before the bypass markers and the permitted roots, so a
    permitted root never carves one back out — the Claude projects tree, where
    the assistant's notebook lives, sits under the permitted agent-data root
    in the dispatch worker.

Both postures (the secrets zone)
    Any open, read or write, of a ``.env`` or ``.env.*`` file under
    ``secret_roots`` (at any depth), of anything under a secret root's
    ``var/runtime`` (the private keys ``osprey up`` mints) or of a
    ``/proc/<...>/environ`` or ``/proc/<...>/cmdline`` file raises
    ``PermissionError``. This check runs
    before the bypass markers and the permitted roots, so nothing carves a
    secret file back out, and under ``write_modes_only_targets`` it still
    applies to reads.

``write_modes_only_targets`` exists for one specific reason: CPython's
``pathlib`` routes through ``io.open``, not ``builtins.open``. Patching
``io.open`` outright would change pathlib *read* behaviour, which the
characterization suite pins. Patching it for write modes only closes
``Path.write_text`` while leaving ``Path.read_text`` exactly as it is today.

LIMIT — defense in depth, not a security boundary
-------------------------------------------------
This guard runs **inside** the child interpreter, in the same module namespace
as the code it is guarding, and it leaves its own restore handle in that
namespace. Code that knows the guard is there can simply take it down::

    _restore_patched_targets()       # the guard's own uninstall, in scope
    open('bui' + 'ld/x', 'w')        # now completely unguarded

That is not a defect to be patched around — nothing rendered *into* the child
can be hidden from the child. It is pinned by a characterization test
(``tests/services/python_executor/test_fs_guard.py::TestTamperLimit``) so the
stance stays a documented fact rather than an assumption someone later mistakes
for a boundary.

Two things the guard deliberately does *not* treat as paths: an integer file
descriptor (it names no path) and any candidate ``os.fsdecode`` cannot read.
Bytes are a path, though — ``fsdecode`` normalizes them before the comparison,
because ``os.fsencode``, ``os.listdir(b'.')`` and C extensions all produce them
in ordinary code that never meant to spell a path unusually.

A name given relative to a directory descriptor (``dir_fd=``, ``src_dir_fd=``,
``dst_dir_fd=``) is judged where the operating system will act on it: joined to
the directory the descriptor names, read from ``/proc/self/fd`` on Linux and
from ``fcntl``'s ``F_GETPATH`` on macOS — never joined to the working
directory, which would refuse a ``shutil.rmtree`` of the agent's own tree for
holding a file named like a protected one, and let a write through a
descriptor of ``build/`` pass. Only on a platform with neither mechanism is
such a call let through unjudged.

The calls that remove or relocate what a path names — the deletes, both sides
of a rename, replace or move, and a link's destination — are also refused when
that path *contains* a protected root: removing the parent removes the entry,
and moving a prepared directory onto a missing parent plants one. They act on a
link and not on its target, so a link is judged where it lies: one in a
protected tree stays whatever it leads to, and one in a writable directory can
be removed though it leads to a protected file. Only a link that leads to a
protected root, or to a directory holding one, is refused anywhere.

What this guard *is* for is the honestly-spelled-around path: the concatenated,
computed or ``os.path``-assembled target that the static pre-execution walker
cannot see, and the ordinary accident where analysis code writes its output one
directory too high. What stops code that is deliberately attacking the boundary
is the operating system — the container's privilege split, where the render
zone and the profile sources are owned by a different user than the one running
agent code. Widening the patch set below raises the cost of an accident and
closes routes reached by mistake; it does not make the guard a sandbox.
"""

import textwrap
from collections.abc import Iterable
from pathlib import Path

# ``open``/``io.open`` mode characters that mean "this call may modify the
# file". Anything else ('r', 'rb', 'rt') is a read. Same set the static walker
# in ``path_policy`` uses, deliberately: a mode the pre-check calls a write
# must not be a read at runtime.
_WRITE_MODE_CHARS = "wax+"

# How each patchable entry point names the paths it may write.
#   "open"     -> (file, mode=...) — write-ness comes from the mode string
#   "os_open"  -> (path, flags)    — write-ness comes from the O_* flags
#   otherwise  -> always a write; one row per argument naming a path the call
#                 may create, overwrite, or delete. Copy *sources* are reads and
#                 are not listed; ``move``/``rename``/``replace`` list both
#                 sides because they remove the original too, and ``link``
#                 lists both because a hard link shares its source's inode:
#                 resolve() does not follow it, so a write through the link
#                 writes the source under a name no rule knows. ``symlink``
#                 lists ``dst`` only: resolve() follows it at every later call.
#
# A row is ``(position, keyword aliases, contains, entry, descriptor keyword)``:
#
# * ``contains`` — the call removes or relocates whatever the path names, so
#   it is refused when that path *contains* a protected root as well as when
#   it lies inside one: deleting or renaming ``plans/`` takes a protected
#   ``plans/seed.ttl`` with it, and renaming or linking a prepared directory
#   onto a protected entry's missing parent plants that entry. Creating a
#   parent, opening a file and a copy destination stay prefix-based — they
#   add to a tree and take nothing out of one.
# * ``entry`` — the call acts on the directory entry the path names, never on
#   what a link leads to: deleting, renaming or replacing a link changes the
#   directory the link lies in. Such a path is judged where the entry lies;
#   every other path where the links lead. The destination of ``shutil.move``
#   is no entry, because a link to a directory receives the file; the
#   ``os.rename`` inside it is judged by its own row.
# * ``descriptor keyword`` — the keyword naming the directory descriptor a
#   relative path argument is resolved against (``dir_fd``, or the
#   ``src_dir_fd``/``dst_dir_fd`` pair), or ``None`` when the call takes none.
_PathArg = tuple[int, tuple[str, ...], bool, bool, str | None]
_PATH_ARGS: dict[str, tuple[_PathArg, ...]] = {
    "os.truncate": ((0, ("path",), False, False, None),),
    "os.remove": ((0, ("path",), True, True, "dir_fd"),),
    "os.unlink": ((0, ("path",), True, True, "dir_fd"),),
    "os.makedirs": ((0, ("name",), False, False, None),),
    "os.mkdir": ((0, ("path",), False, False, "dir_fd"),),
    "os.rmdir": ((0, ("path",), True, True, "dir_fd"),),
    "os.removedirs": ((0, ("name",), True, True, None),),
    "os.symlink": ((1, ("dst",), True, True, "dir_fd"),),
    "os.link": (
        (0, ("src",), False, False, "src_dir_fd"),
        (1, ("dst",), True, True, "dst_dir_fd"),
    ),
    "shutil.rmtree": ((0, ("path",), True, True, "dir_fd"),),
    "os.rename": ((0, ("src",), True, True, "src_dir_fd"), (1, ("dst",), True, True, "dst_dir_fd")),
    "os.replace": (
        (0, ("src",), True, True, "src_dir_fd"),
        (1, ("dst",), True, True, "dst_dir_fd"),
    ),
    "shutil.move": ((0, ("src",), True, True, None), (1, ("dst",), True, False, None)),
    "shutil.copy": ((1, ("dst",), False, False, None),),
    "shutil.copy2": ((1, ("dst",), False, False, None),),
    "shutil.copyfile": ((1, ("dst",), False, False, None),),
    # ``os`` re-exports these from ``posix`` at import time, so ``os.remove``
    # and ``posix.remove`` are two module-dict entries pointing at one C
    # function. Rebinding one does not reach the other, which makes the
    # private module an unpatched route to every primitive above it.
    # ``makedirs``/``removedirs`` have no twin here: they are pure Python in
    # ``os`` and reach the filesystem through ``mkdir``/``rmdir``.
    "posix.truncate": ((0, ("path",), False, False, None),),
    "posix.remove": ((0, ("path",), True, True, "dir_fd"),),
    "posix.unlink": ((0, ("path",), True, True, "dir_fd"),),
    "posix.mkdir": ((0, ("path",), False, False, "dir_fd"),),
    "posix.rmdir": ((0, ("path",), True, True, "dir_fd"),),
    "posix.symlink": ((1, ("dst",), True, True, "dir_fd"),),
    "posix.link": (
        (0, ("src",), False, False, "src_dir_fd"),
        (1, ("dst",), True, True, "dst_dir_fd"),
    ),
    "posix.rename": (
        (0, ("src",), True, True, "src_dir_fd"),
        (1, ("dst",), True, True, "dst_dir_fd"),
    ),
    "posix.replace": (
        (0, ("src",), True, True, "src_dir_fd"),
        (1, ("dst",), True, True, "dst_dir_fd"),
    ),
}

# Entry points whose write-ness is decided by an argument rather than by being
# a write at all. Only these can be patched for write modes only.
_MODE_BEARING_TARGETS = ("builtins.open", "io.open", "_io.open")
_FLAG_BEARING_TARGETS = ("os.open", "posix.open")

#: Every entry point the executor patches. Wide on purpose: ``builtins.open``
#: alone leaves ``os.remove``, ``shutil.rmtree`` and pathlib as open routes
#: into the render zone. Directory removal (``os.rmdir``/``os.removedirs``) and
#: link creation (``os.symlink``/``os.link``) are here for the same reason —
#: dropping ``build/`` and planting a new entry inside it are both writes to the
#: render zone, whichever call spells them. The private aliases (``_io.open``,
#: ``posix.*``) are here because a module-dict entry is what gets rebound, not
#: the function object: ``io.open is _io.open`` and ``os.remove is
#: posix.remove``, so patching only the public name leaves the private one as a
#: live route to the same primitive. Absentees are skipped at install time, so
#: naming a platform-specific entry point here costs nothing.
EXECUTOR_PATCH_TARGETS: tuple[str, ...] = (
    "builtins.open",
    "io.open",
    "_io.open",
    "os.open",
    "os.truncate",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.makedirs",
    "os.mkdir",
    "os.symlink",
    "os.link",
    "posix.open",
    "posix.truncate",
    "posix.remove",
    "posix.unlink",
    "posix.rmdir",
    "posix.rename",
    "posix.replace",
    "posix.mkdir",
    "posix.symlink",
    "posix.link",
    "shutil.copy",
    "shutil.copy2",
    "shutil.copyfile",
    "shutil.move",
    "shutil.rmtree",
)

#: The sandbox's write-modes-only set: closes ``Path.write_text`` without
#: touching ``Path.read_text``.
SANDBOX_WRITE_MODES_ONLY_TARGETS: tuple[str, ...] = ("io.open", "_io.open")

#: What the visualization sandbox patches outright: the executor's entry points
#: without the two above, so pathlib reads keep passing.
SANDBOX_PATCH_TARGETS: tuple[str, ...] = tuple(
    target for target in EXECUTOR_PATCH_TARGETS if target not in SANDBOX_WRITE_MODES_ONLY_TARGETS
)

_SUPPORTED_TARGETS: tuple[str, ...] = (
    *_MODE_BEARING_TARGETS,
    *_FLAG_BEARING_TARGETS,
    *_PATH_ARGS,
)

_MODULE_ALIASES = {
    "builtins": "_osprey_builtins",
    "io": "_osprey_io",
    "_io": "_osprey_c_io",
    "os": "_osprey_os",
    "posix": "_osprey_posix",
    "shutil": "_osprey_shutil",
}

#: Modules the emitted guard rebinds names in. Exported because the static
#: walker (``path_policy``) refuses ``importlib.reload`` of any of them: a
#: reload re-executes the module and restores its original attributes, taking
#: the guard's patches with them, and no patched entry point is ever called on
#: the way — so the runtime guard cannot see it happen.
GUARDED_MODULES: tuple[str, ...] = tuple(_MODULE_ALIASES)

# Refusal wording. The sandbox's two message shapes — a ``Sandbox:`` prefix
# with a "write denied" or "access denied" fragment — are pinned by
# tests/mcp_server/test_sandbox_guard_characterization.py, so they are
# reproduced here character-for-character up to the trailing explanation.
# The prefix is a parameter because the executor's refusals have to carry a
# marker its audit path scans for.
DEFAULT_ALLOWLIST_PREFIX = "Sandbox:"
DEFAULT_DENYLIST_PREFIX = "Protected path:"

_WRITE_DETAIL_ALLOWLIST = "Writes are only allowed in permitted directories."
_ACCESS_DETAIL_ALLOWLIST = "Only permitted and read-only directories are allowed."
_WRITE_DETAIL_DENYLIST = "This location is protected and cannot be modified by executed code."
_SECRET_DETAIL = "Secret files and process environments cannot be opened by executed code."  # noqa: S105 -- names a refusal message, holds no secret


def _root_tuple(roots: Iterable[str | Path]) -> tuple[str, ...]:
    """Normalize *roots* to a repr-able tuple of strings.

    No ``resolve()`` here on purpose: the caller resolves in the parent, where
    the real layout is known. Resolving a second time would be harmless for a
    good caller and would silently paper over a bad one.
    """
    return tuple(str(root) for root in roots)


def render_fs_guard(
    *,
    default_deny: bool,
    permitted_roots: Iterable[str | Path],
    protected_roots: Iterable[str | Path],
    read_roots: Iterable[str | Path],
    bypass_prefixes: Iterable[str] = (),
    patch_targets: Iterable[str] = EXECUTOR_PATCH_TARGETS,
    write_modes_only_targets: Iterable[str] = (),
    refusal_prefix: str | None = None,
    secret_roots: Iterable[str | Path] = (),
    secret_paths: Iterable[str | Path] = (),
    protected_paths: Iterable[str | Path] | None = None,
) -> str:
    """Render the filesystem guard as source code to embed in a child script.

    :param default_deny: ``True`` for the sandbox's allowlist posture,
        ``False`` for the executor's denylist posture.
    :param permitted_roots: Read *and* write allowed. Checked ahead of
        ``protected_roots``, so it carves exceptions out of them.
    :param protected_roots: Denylist posture only — writes landing here are
        refused.
    :param read_roots: Allowlist posture only — readable, writes refused
        unless a permitted root lies nearer to the path.
    :param bypass_prefixes: Markers matched by *containment* against the
        resolved path; a hit allows a read and never a write. The sandbox passes
        ``('site-packages', 'lib/python', sys.prefix)``, which mixes substring
        markers with a true prefix — containment subsumes both, and the only
        paths it additionally admits embed the venv prefix mid-path.
    :param patch_targets: Dotted names to rebind outright.
    :param write_modes_only_targets: Mode-bearing dotted names to rebind for
        write modes only; reads pass through untouched.
    :param refusal_prefix: Leading text on every refusal. Defaults to
        ``Sandbox:`` under ``default_deny`` and ``Protected path:`` otherwise.
    :param secret_roots: Both postures — a ``.env`` or ``.env.*`` file at any
        depth under one of these, and anything under its
        :data:`~osprey.utils.workspace.RUNTIME_DIR_RELPATH`, is refused for
        read and write, ahead of every other rule. ``/proc/<...>/environ`` and ``/proc/<...>/cmdline`` are
        refused whatever this holds.
    :param secret_paths: Both postures — further resolved files and folders
        refused like the secret roots' own. The executor passes none: agent code
        opens the configured private key there to connect.
    :param protected_paths: Both postures — resolved locations a write may not
        land in, nor a delete or move hold, checked ahead of the bypass
        markers and the permitted roots. Baked into the emitted source like
        the root tuples. ``None`` takes
        :func:`osprey.utils.workspace.protected_write_paths`, resolved here in
        the parent.
    :returns: Left-aligned Python source. Indent it yourself
        (``textwrap.indent``) if it lands inside a block.
    :raises ValueError: On an unknown target, a non-mode-bearing name in
        ``write_modes_only_targets``, a name in both target sets, or an empty
        ``refusal_prefix``.
    """
    patch_targets = tuple(patch_targets)
    write_modes_only_targets = tuple(write_modes_only_targets)

    unknown = [
        t for t in (*patch_targets, *write_modes_only_targets) if t not in _SUPPORTED_TARGETS
    ]
    if unknown:
        raise ValueError(
            f"unsupported fs guard target(s): {unknown!r}. Supported: {list(_SUPPORTED_TARGETS)!r}"
        )
    not_mode_bearing = [t for t in write_modes_only_targets if t not in _MODE_BEARING_TARGETS]
    if not_mode_bearing:
        raise ValueError(
            f"write_modes_only_targets may only name mode-bearing entry points "
            f"{list(_MODE_BEARING_TARGETS)!r}; got {not_mode_bearing!r}. Everything else "
            f"({', '.join(sorted((*_PATH_ARGS, *_FLAG_BEARING_TARGETS)))}) is a write "
            f"by construction."
        )
    both = [t for t in write_modes_only_targets if t in patch_targets]
    if both:
        raise ValueError(
            f"target(s) {both!r} appear in both patch_targets and write_modes_only_targets; "
            f"a name can only be rebound once."
        )

    prefix = refusal_prefix
    if prefix is None:
        prefix = DEFAULT_ALLOWLIST_PREFIX if default_deny else DEFAULT_DENYLIST_PREFIX
    if not prefix.strip():
        raise ValueError("refusal_prefix must be non-empty — refusals are matched by their prefix")

    write_detail = _WRITE_DETAIL_ALLOWLIST if default_deny else _WRITE_DETAIL_DENYLIST
    if protected_paths is None:
        from osprey.utils.workspace import protected_write_paths

        protected_paths = protected_write_paths()

    from osprey.utils.workspace import RUNTIME_DIR_RELPATH

    secret_roots = _root_tuple(secret_roots)
    secret_paths = (
        *(str(Path(root) / RUNTIME_DIR_RELPATH) for root in secret_roots),
        *_root_tuple(secret_paths),
    )

    # (dotted, kind, path-arg spec, write-modes-only) — one row per rebound
    # name, consumed by a single loop in the emitted code.
    table: list[tuple[str, str, tuple[_PathArg, ...], bool]] = []
    for dotted in (*patch_targets, *write_modes_only_targets):
        write_only = dotted in write_modes_only_targets
        if dotted in _MODE_BEARING_TARGETS:
            kind = "open"
        elif dotted in _FLAG_BEARING_TARGETS:
            kind = "os_open"
        else:
            kind = "paths"
        table.append((dotted, kind, _PATH_ARGS.get(dotted, ()), write_only))

    modules_literal = ", ".join(f'"{name}": {alias}' for name, alias in _MODULE_ALIASES.items())

    return textwrap.dedent(
        f'''
        # --- OSPREY filesystem guard (generated by render_fs_guard) ----------
        # Self-contained: imports nothing from osprey, because the child that
        # runs this may not have osprey importable at all.
        import builtins as _osprey_builtins
        import io as _osprey_io
        import os as _osprey_os
        import shutil as _osprey_shutil
        from pathlib import Path as _OspreyGuardPath

        # Private aliases of the same primitives. Both are absent on some
        # platforms and implementations (``posix`` on Windows), and a missing
        # module is left as None: the install loop's ``hasattr`` check skips
        # it exactly as it skips a missing attribute.
        try:
            import _io as _osprey_c_io
        except ImportError:
            _osprey_c_io = None
        try:
            import posix as _osprey_posix
        except ImportError:
            _osprey_posix = None
        try:
            import fcntl as _osprey_fcntl
        except ImportError:
            _osprey_fcntl = None

        _OSPREY_FS_DEFAULT_DENY = {default_deny!r}
        _OSPREY_FS_PERMITTED = {_root_tuple(permitted_roots)!r}
        _OSPREY_FS_PROTECTED = {_root_tuple(protected_roots)!r}
        _OSPREY_FS_PROTECTED_PATHS = {_root_tuple(protected_paths)!r}
        _OSPREY_FS_PROTECTED_DETAIL = {_WRITE_DETAIL_DENYLIST!r}
        _OSPREY_FS_READ_ROOTS = {_root_tuple(read_roots)!r}
        _OSPREY_FS_BYPASS = {tuple(bypass_prefixes)!r}
        _OSPREY_FS_PREFIX = {prefix!r}
        _OSPREY_FS_WRITE_DETAIL = {write_detail!r}
        _OSPREY_FS_ACCESS_DETAIL = {_ACCESS_DETAIL_ALLOWLIST!r}
        _OSPREY_FS_WRITE_MODE_CHARS = {_WRITE_MODE_CHARS!r}
        _OSPREY_FS_SECRET_ROOTS = {secret_roots!r}
        _OSPREY_FS_SECRET_PATHS = {secret_paths!r}
        _OSPREY_FS_SECRET_DETAIL = {_SECRET_DETAIL!r}
        _OSPREY_FS_TARGETS = {tuple(table)!r}
        _OSPREY_FS_MODULES = {{{modules_literal}}}
        # A write for os.open purposes: any flag that can create, extend or
        # shorten the file. O_EXCL implies O_CREAT and needs no entry.
        _OSPREY_FS_OS_WRITE_FLAGS = (
            _osprey_os.O_WRONLY
            | _osprey_os.O_RDWR
            | _osprey_os.O_CREAT
            | _osprey_os.O_APPEND
            | _osprey_os.O_TRUNC
        )

        # How a directory descriptor is turned back into the directory it
        # names: the proc filesystem's per-descriptor link on Linux, the
        # file-control path query on macOS. Where neither exists, a name given
        # relative to a descriptor cannot be judged and the call is let
        # through, as a bare integer descriptor is.
        _OSPREY_FS_PROC_FD = "/proc/self/fd"
        _OSPREY_FS_HAS_PROC_FD = _osprey_os.path.isdir(_OSPREY_FS_PROC_FD)
        _OSPREY_FS_F_GETPATH = getattr(_osprey_fcntl, "F_GETPATH", None)
        # The buffer the file-control query writes the path into: MAXPATHLEN.
        _OSPREY_FS_F_GETPATH_SIZE = 1024

        # Originals, captured BEFORE the corresponding name is rebound. This is
        # also the restore table: a name absent here was never patched.
        _osprey_fs_originals = {{}}


        def _osprey_fs_is_write_mode(mode):
            """True when an open() mode string may modify the file."""
            try:
                mode = str(mode)
            except Exception:
                # An unreadable mode is treated as a write: the guard errs
                # toward refusing, never toward letting an unknown call past.
                return True
            return any(_ch in mode for _ch in _OSPREY_FS_WRITE_MODE_CHARS)


        def _osprey_fs_under(path, roots):
            for _root in roots:
                try:
                    path.relative_to(_root)
                    return True
                except ValueError:
                    continue
            return False


        def _osprey_fs_contains(path, roots):
            """The first of *roots* that lies inside *path* (or is it), else None."""
            for _root in roots:
                try:
                    _OspreyGuardPath(_root).relative_to(path)
                    return _root
                except ValueError:
                    continue
            return None


        def _osprey_fs_descriptor_dir(dir_fd):
            """The directory *dir_fd* names, or None where no mechanism can say."""
            _fd = dir_fd.__index__()
            if _OSPREY_FS_HAS_PROC_FD:
                return _osprey_os.readlink(f"{{_OSPREY_FS_PROC_FD}}/{{_fd}}")
            if _OSPREY_FS_F_GETPATH is not None:
                _raw = _osprey_fcntl.fcntl(
                    _fd, _OSPREY_FS_F_GETPATH, bytes(_OSPREY_FS_F_GETPATH_SIZE)
                )
                return _osprey_os.fsdecode(_raw.split(b"\\0", 1)[0])
            return None


        def _osprey_fs_anchor(candidate, dir_fd):
            """The path to judge for *candidate*, which may be relative to *dir_fd*.

            The candidate itself when no descriptor applies (none given, an
            integer descriptor as the path, or an absolute path, which the
            operating system resolves without the descriptor). The name joined
            to the descriptor's directory when one does. ``None`` when this
            platform cannot say which directory a descriptor names.
            """
            if dir_fd is None or isinstance(candidate, int):
                return candidate
            try:
                _text = _osprey_os.fsdecode(candidate)
            except (TypeError, ValueError):
                return candidate
            if _osprey_os.path.isabs(_text):
                return candidate
            try:
                _base = _osprey_fs_descriptor_dir(dir_fd)
            except (AttributeError, TypeError, ValueError, OSError):
                # Not a live descriptor, so the real call fails on it anyway.
                # Judged against the working directory meanwhile, which can
                # only refuse more, never less.
                return candidate
            if _base is None:
                return None
            return _osprey_os.path.join(_base, _text)


        def _osprey_fs_is_secret(path):
            """True for an env-chain file, a minted key or a /proc environment.

            The name and the secret roots are compared casefolded. On a
            case-insensitive filesystem (macOS's default) ``.ENV`` and
            ``PROJECT/.env`` open the secret file, and resolve() keeps the
            spelling it was given, so a comparison keyed on case lets them
            through. On a case-sensitive filesystem the fold only widens the
            refusal to files spelled like a secret.
            """
            _name = path.name.casefold()
            _folded = _OspreyGuardPath(str(path).casefold())
            _paths = tuple(str(_path).casefold() for _path in _OSPREY_FS_SECRET_PATHS)
            if _osprey_fs_under(_folded, _paths):
                return True
            if _name == ".env" or _name.startswith(".env."):
                _roots = tuple(str(_root).casefold() for _root in _OSPREY_FS_SECRET_ROOTS)
                if _osprey_fs_under(_folded, _roots):
                    return True
            _parts = path.parts
            return len(_parts) > 2 and _parts[1] == "proc" and _name in ("environ", "cmdline")


        def _osprey_fs_secret_check(candidate, is_write, follow=True):
            """Refuse *candidate* when it names a secret file, in either posture.

            With *follow* false, *candidate* is judged by its own name and place.
            """
            if isinstance(candidate, int):
                return
            try:
                path = _OspreyGuardPath(_osprey_os.fsdecode(candidate))
                if follow:
                    path = path.resolve()
            except (TypeError, ValueError):
                return
            if _osprey_fs_is_secret(path):
                _action = "write" if is_write else "read"
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} {{_action}} denied for '{{path}}'. "
                    f"{{_OSPREY_FS_SECRET_DETAIL}}"
                )


        def _osprey_fs_protected_check(path, contains):
            """Refuse a write into, or a removal holding, a protected path.

            Compared casefolded, like the secret roots: on a case-insensitive
            filesystem ``~/.Claude/Projects`` opens the protected tree, and
            resolve() keeps the spelling it was given.
            """
            _folded = _OspreyGuardPath(str(path).casefold())
            _roots = {{str(_root).casefold(): _root for _root in _OSPREY_FS_PROTECTED_PATHS}}
            if _osprey_fs_under(_folded, tuple(_roots)):
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}'. "
                    f"{{_OSPREY_FS_PROTECTED_DETAIL}}"
                )
            _held = _osprey_fs_contains(_folded, tuple(_roots)) if contains else None
            if _held is not None:
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}': it contains the "
                    f"protected location '{{_roots[_held]}}'. {{_OSPREY_FS_PROTECTED_DETAIL}}"
                )


        def _osprey_fs_depth(path, roots):
            """How many parts the nearest of *roots* above *path* has; 0 for none."""
            return max(
                (
                    len(_OspreyGuardPath(_root).parts)
                    for _root in roots
                    if _osprey_fs_under(path, (_root,))
                ),
                default=0,
            )


        def _osprey_fs_read_root_check(path, contains):
            """Refuse a write whose nearest root is a read root, or a removal holding one.

            The read roots are compared casefolded, like the protected paths;
            the permitted roots are not, so an unusual spelling only refuses more.
            """
            _folded = _OspreyGuardPath(str(path).casefold())
            _roots = {{str(_root).casefold(): _root for _root in _OSPREY_FS_READ_ROOTS}}
            _depth = _osprey_fs_depth(_folded, tuple(_roots))
            if _depth and _depth >= _osprey_fs_depth(path, _OSPREY_FS_PERMITTED):
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}'. "
                    f"{{_OSPREY_FS_WRITE_DETAIL}}"
                )
            _held = _osprey_fs_contains(_folded, tuple(_roots)) if contains else None
            if _held is not None:
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}': it contains the "
                    f"read-only location '{{_roots[_held]}}'. {{_OSPREY_FS_WRITE_DETAIL}}"
                )


        def _osprey_fs_entry(candidate):
            """Where the directory entry *candidate* names lies, its links not followed.

            A name ending in a separator or a dot is followed: the operating
            system follows it too, and acts on the directory the link leads to.
            """
            _head, _name = _osprey_os.path.split(_osprey_os.fsdecode(candidate))
            if _name in ("", ".", ".."):
                return _OspreyGuardPath(_osprey_os.fsdecode(candidate)).resolve()
            return _OspreyGuardPath(_head).resolve() / _name


        def _osprey_fs_leads_check(path, target):
            """Refuse to remove the link *path* when *target* is or holds a guarded root."""
            _roots = {{
                str(_root).casefold(): _root
                for _root in (
                    *_OSPREY_FS_PROTECTED_PATHS,
                    *_OSPREY_FS_PROTECTED,
                    *_OSPREY_FS_READ_ROOTS,
                )
            }}
            _held = _osprey_fs_contains(
                _OspreyGuardPath(str(target).casefold()), tuple(_roots)
            )
            if _held is not None:
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}': it leads to the "
                    f"protected location '{{_roots[_held]}}'. {{_OSPREY_FS_PROTECTED_DETAIL}}"
                )


        def _osprey_fs_check(candidate, is_write, contains=False, entry=False, dir_fd=None):
            """Refuse *candidate* or return quietly. The whole policy is here.

            *contains* marks a call that removes or relocates what the path
            names, refused also when the path holds a protected root. *entry*
            marks one that acts on a link and not on its target. *dir_fd*
            is the directory descriptor a relative *candidate* is resolved
            against, never the working directory.
            """
            candidate = _osprey_fs_anchor(candidate, dir_fd)
            if candidate is None:
                return
            # First, so no bypass marker or permitted root reopens a secret file.
            _osprey_fs_secret_check(candidate, is_write)
            if isinstance(candidate, int):
                # An already-open file descriptor. It names no path, so there
                # is nothing to judge and nothing to refuse; the call goes
                # through to the real function. Checked first because fsdecode
                # raises on an int, and an int must not reach the fallback
                # below — that fallback lets the call past for the same reason,
                # but only after it has stopped trying to read a path.
                return
            try:
                # fsdecode, not Path() directly: bytes are a first-class path
                # type everywhere in os, and they arrive by accident from
                # os.fsencode, os.listdir(b'.') and C extensions handing back
                # what they were given. Path(b'...') raises TypeError, which
                # the fallback below would read as "no path here" and allow.
                path = _OspreyGuardPath(_osprey_os.fsdecode(candidate)).resolve()
                if entry:
                    target, path = path, _osprey_fs_entry(candidate)
            except (TypeError, ValueError):
                # Not a filesystem path at all. Nothing to refuse.
                return
            if entry and path != target:
                _osprey_fs_secret_check(path, is_write, follow=False)
                _osprey_fs_leads_check(path, target)
            if is_write:
                # Ahead of the permitted roots, so none carves a protected
                # path back out.
                _osprey_fs_protected_check(path, contains)
                if _OSPREY_FS_DEFAULT_DENY:
                    _osprey_fs_read_root_check(path, contains)
            else:
                path_str = str(path)
                for _marker in _OSPREY_FS_BYPASS:
                    if _marker and _marker in path_str:
                        return
            if _osprey_fs_under(path, _OSPREY_FS_PERMITTED):
                return
            if _OSPREY_FS_DEFAULT_DENY:
                if not is_write and _osprey_fs_under(path, _OSPREY_FS_READ_ROOTS):
                    return
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} access denied for '{{path}}'. "
                    f"{{_OSPREY_FS_ACCESS_DETAIL}}"
                )
            if not is_write:
                return
            if _osprey_fs_under(path, _OSPREY_FS_PROTECTED):
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}'. "
                    f"{{_OSPREY_FS_WRITE_DETAIL}}"
                )
            _held = _osprey_fs_contains(path, _OSPREY_FS_PROTECTED) if contains else None
            if _held is not None:
                raise PermissionError(
                    f"{{_OSPREY_FS_PREFIX}} write denied for '{{path}}': it contains the "
                    f"protected location '{{_held}}'. {{_OSPREY_FS_WRITE_DETAIL}}"
                )


        def _osprey_fs_capture(dotted):
            _module_name, _attr = dotted.rsplit(".", 1)
            _original = getattr(_OSPREY_FS_MODULES[_module_name], _attr)
            _osprey_fs_originals[dotted] = _original
            return _original


        _OSPREY_FS_NULL = _osprey_os.devnull


        def _osprey_fs_is_null(candidate):
            """True for the null device, which subprocess opens to write and keeps nothing."""
            try:
                return _osprey_os.fsdecode(candidate) == _OSPREY_FS_NULL
            except TypeError:
                return False


        def _osprey_fs_wrap_open(dotted, write_modes_only):
            _original = _osprey_fs_capture(dotted)

            def _osprey_guarded_open(file, mode="r", *args, **kwargs):
                if _osprey_fs_is_null(file):
                    return _original(file, mode, *args, **kwargs)
                _is_write = _osprey_fs_is_write_mode(mode)
                if _is_write or not write_modes_only:
                    _osprey_fs_check(file, _is_write)
                else:
                    _osprey_fs_secret_check(file, False)
                return _original(file, mode, *args, **kwargs)

            return _osprey_guarded_open


        def _osprey_fs_wrap_os_open(dotted):
            _original = _osprey_fs_capture(dotted)

            def _osprey_guarded_os_open(path, flags, *args, **kwargs):
                if not _osprey_fs_is_null(path):
                    _osprey_fs_check(
                        path,
                        bool(flags & _OSPREY_FS_OS_WRITE_FLAGS),
                        dir_fd=kwargs.get("dir_fd"),
                    )
                return _original(path, flags, *args, **kwargs)

            return _osprey_guarded_os_open


        def _osprey_fs_wrap_paths(dotted, spec):
            _original = _osprey_fs_capture(dotted)

            def _osprey_guarded_paths(*args, **kwargs):
                for _position, _names, _contains, _entry, _fd_keyword in spec:
                    _dir_fd = kwargs.get(_fd_keyword) if _fd_keyword else None
                    if len(args) > _position:
                        _osprey_fs_check(args[_position], True, _contains, _entry, _dir_fd)
                        continue
                    for _name in _names:
                        if _name in kwargs:
                            _osprey_fs_check(kwargs[_name], True, _contains, _entry, _dir_fd)
                            break
                return _original(*args, **kwargs)

            return _osprey_guarded_paths


        def _install_patched_targets():
            for _dotted, _kind, _spec, _write_only in _OSPREY_FS_TARGETS:
                _module_name, _attr = _dotted.rsplit(".", 1)
                _module = _OSPREY_FS_MODULES[_module_name]
                if not hasattr(_module, _attr):
                    # Platform-specific absentee (os.truncate on some
                    # systems). Nothing to patch, nothing to restore.
                    continue
                if _kind == "open":
                    _replacement = _osprey_fs_wrap_open(_dotted, _write_only)
                elif _kind == "os_open":
                    _replacement = _osprey_fs_wrap_os_open(_dotted)
                else:
                    _replacement = _osprey_fs_wrap_paths(_dotted, _spec)
                setattr(_module, _attr, _replacement)


        def _restore_patched_targets():
            """Put every rebound name back. Idempotent, and safe in a finally."""
            for _dotted, _original in list(_osprey_fs_originals.items()):
                _module_name, _attr = _dotted.rsplit(".", 1)
                setattr(_OSPREY_FS_MODULES[_module_name], _attr, _original)
            _osprey_fs_originals.clear()


        _install_patched_targets()
        # --- end OSPREY filesystem guard ------------------------------------
        '''
    ).lstrip("\n")
