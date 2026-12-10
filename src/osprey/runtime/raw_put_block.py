"""Refuse raw control-system access inside a Python process.

The block has three modes. ``readonly`` refuses every write and closes the
routes out of Python a write could take; ``armed`` refuses a raw client put
the connector's write door did not open; ``no_client`` refuses the client
itself. The first two share one patching engine that takes a replacement per
mode, and ``no_client`` uses the same engine for its deferred loader rows.

``install("armed", ...)`` is the block of a run with writes on. A write reaches
the machine through a connector, which checks and records it, so every raw
client put a table names is replaced by one that calls through only while a
connector holds the write door open (``osprey_connectors``' ``write_door``,
imported on each call) and otherwise logs a warning and raises
``ChannelWriteBlockedError`` with reason ``RAW_CLIENT_WRITE``, naming the
channel the call was aimed at. Where ``osprey_connectors`` is not importable
there is no connector and no door, and the refusal is a stdlib ``RuntimeError``
carrying the marker the caller passed. The rpc and Tango command rows are
refused with their own texts when the caller asks, and left alone otherwise.
A provider row answers per channel: pvaPy's ``Channel`` speaks Channel Access
as well as PVAccess, so its constructor is wrapped to record the provider each
channel was opened on, and a put is refused like any raw put unless the channel
is a PVAccess one, which calls through untouched. A request row answers per
request: OPC UA sends every service call, reads included, through one funnel,
so a funnel call is refused like a raw put when its request asks for a write
service or cannot be identified, and calls through otherwise. Armed mode patches exactly
the rows it is passed: no escape route, no process spawning and no ``ctypes``
loader, all of which the readonly mode closes.

``install("readonly", ...)`` replaces every write entry point a table names with
a function that refuses, and closes every route out of Python that could reach
one. It is the runtime half of a readonly run: the pre-execution regex sees only
the standard spellings of a write, and ``from epics import caput as _w`` evades
it, so the refusal has to be in place before the user code runs.

``install("no_client", ...)`` is the block of a process that may hold no
control-system client at all, for reads and writes alike: its one route to the
machine is ``osprey.runtime``, which reaches a connector in another process.
Importing a client package raises ``ClientLibraryRefusedError`` with reason
``RAW_CLIENT_IMPORT`` from a ``sys.meta_path`` finder placed first, so a
framework that brings a client with it is refused at its own import while one
that does not imports normally. Loading a client shared library raises the
same error from the loaders every ``ctypes`` spelling funnels into
(``ctypes._dlopen`` and ``_ctypes.dlopen``) and from the deferred loader rows it
is passed (``cffi``'s ``FFI.dlopen``): a library is refused by its basename
before it loads, and after it loads when it exports a Channel Access symbol, so
a renamed copy of ``libca`` is refused too. On Windows the loader has no symbol
lookup, and a library is refused by name only. A client imported before the
install cannot be unloaded honestly, so the install itself raises. There are
no escape-route rows: the process keeps ``subprocess`` for package installs,
git and plotting, and a fresh interpreter it starts carries no block.

This module is stdlib-only at module scope and importing it has no side effects.
Both properties are load-bearing: the executor embeds this file's *source* into
the script it runs and executes it in a private namespace, so the guard holds in
an interpreter where ``osprey`` itself cannot be imported, and no name it
defines leaks into the user code. The tables arrive as literal arguments for the
same reason — nothing here reads them from ``osprey``.

``install`` is re-entrant. A second call in the same process adds a second
finder that skips the first, wraps no loader twice, and refuses what the first
already refused; an armed replacement is recognised and never wrapped again.

The table covers three kinds of route: the control-system client libraries
themselves, the process-spawning surface that could shell out to ``caput``, and
loading a shared library, which reaches Channel Access without importing any
client package at all. A readonly run still reads through ``osprey.runtime``,
whose EPICS connector is aioca, and aioca reaches Channel Access through the
``libca`` handle ``epicscorelibs.ca.cadef`` loads with ``ctypes`` in its module
body. That row precedes the loader rows, so the handle is loaded at install,
before the loader is gated, and no library load is needed after it. Every later
load refuses, including the one a user-installed pyepics would make.

The gate is the loader every ``ctypes`` spelling funnels into
(``ctypes._dlopen``, which is ``_ctypes.dlopen``) and cffi's ``FFI.dlopen``
beside it. A readonly run replaces each with a refusal that holds no loader,
because it lets no load through; the ``no_client`` mode wraps the loader
instead, because it lets every non-client library load. No spelling of the
loader class (``cdll._dlltype``, ``type(handle)``, a subclass, a reference
bound before the install) loads around it. Symbol
lookup is gated at the class: ``CDLL.__getitem__``, which attribute access
resolves through, refuses the put symbols on every handle. That reaches the
handles loaded before the gate — ``epicscorelibs.ca.cadef.libca``, which aioca
reads through, and ``ctypes.pythonapi``, which resolves libca's symbols once it
is loaded ``RTLD_GLOBAL``. A put symbol a handle already resolved is cached on
the instance, so the table closes those on ``cadef.libca`` by name. What stays
open is building a function pointer by hand — from ``ctypes._CFuncPtr``, a
``CFUNCTYPE`` prototype or a handle's ``_FuncPtr``, given a symbol name or a
``_ctypes.dlsym`` address — because the type every one of those constructs is
an immutable C type the guard cannot
patch. That is the same floor as any other immutable C type, below which
``ctypes`` is arbitrary memory access.

Each patched attribute is also followed back to the module that defined it, so
a write a package merely re-exports refuses under both of its spellings. That
step covers the defining modules no table can enumerate — PyTango defines its
writes in ``tango.device_proxy`` and ``tango.connection`` and binds them onto
``DeviceProxy``, and every binding has its own such layout.

The two halves of the table are patched at different moments. The eager rows
(clients and escape routes) are resolved and refused at install, because a
readonly script may not import a client at all and because a client module may
load a shared library while it executes. The deferred rows (acquisition
frameworks) are refused when their module is imported, through a
``sys.meta_path`` finder that wraps the located loader, because those are the
rows a readonly script is allowed to import and a script that imports neither
should not pay for them. A framework already imported at install is patched on
the spot.
"""

import contextlib
import importlib
import inspect
import logging
import os
import platform
import sys
import weakref
from collections.abc import Callable, Iterable, Mapping
from typing import Any

#: The shared-library loader rows, by ``(dotted, attr)``, each shaped like
#: ``_ctypes.dlopen`` or like cffi's ``FFI.dlopen``, and the symbol lookup on
#: every ``ctypes`` handle. A readonly run refuses every load through a callable
#: that holds no loader; the ``no_client`` mode wraps the loader, because it
#: lets non-client libraries through.
_CTYPES_LOADER_ROWS = frozenset(
    {("ctypes", "_dlopen"), ("_ctypes", "dlopen"), ("_ctypes", "LoadLibrary")}
)
_FFI_LOADER_ROWS = frozenset({("cffi.api.FFI", "dlopen")})
_SYMBOL_LOOKUP_ROW = ("ctypes.CDLL", "__getitem__")

#: The stdlib resolutions that load native code or spawn a process lazily, on
#: first use, each with a label a test or a failure can name. A readonly run
#: resolves every row before it closes the gate, while loading and spawning are
#: still allowed; once resolved, each answers from its cache, so a library that
#: makes the lookup later imports under the gate.
_STDLIB_WARMUPS: tuple[tuple[str, Callable[[], object]], ...] = (
    # Resolved by shelling out to ``uname -p`` on first read; h5py reads it
    # while ``import at`` initialises its type layer.
    ("platform.processor", platform.processor),
    # From CPython 3.14 the module loads libc while it is imported, and
    # threadpoolctl imports it under ``scipy.io``.
    ("ctypes.util", lambda: importlib.import_module("ctypes.util")),
)

#: Put entry points no library handle resolves in a readonly run, and which are
#: closed on the instance of a handle that already resolved them.
_HANDLE_PUT_SYMBOLS = ("ca_array_put", "ca_array_put_callback", "ca_sg_array_put")

#: Attribute every finder and loader this module installs carries, so a second
#: install recognises the first and neither delegates to the other.
_GUARD_ATTR = "_osprey_readonly_guard"

#: Attribute every replacement armed mode installs carries, so a second install,
#: a re-export or the pvaPy sweep finds it already in place and leaves it.
_ARMED_ATTR = "_osprey_armed_block"

#: Attribute every gated shared-library loader carries, whichever mode
#: installed it, so a second install finds it in place and never wraps it again.
_LOADER_GATE_ATTR = "_osprey_loader_gate"

#: Logger armed refusals are reported under. Spelled out, not ``__name__``: the
#: executor runs this source in a namespace that has no module name.
_LOGGER_NAME = "osprey.runtime.raw_put_block"

Rows = Iterable[tuple[str, Iterable[str]]]

#: ``replacement(dotted, attr, original, owner)`` -> what replaces *original*.
Replacement = Callable[[str, str, Any, Any], Any]


def _resolve(dotted: str) -> Any:
    """Import the longest importable prefix of *dotted*, then walk attributes.

    One spelling for modules, module attributes and classes alike. Returns None
    when the target is not present, which is the ordinary case for most of the
    table — an uninstalled library, or an optional flavour of an installed one.
    That case has to stay SILENT: it is true on every ordinary deployment, and a
    warning per absent target would print on every readonly run.
    """
    parts = dotted.split(".")
    for _cut in range(len(parts), 0, -1):
        fullname = ".".join(parts[:_cut])
        try:
            module = importlib.import_module(fullname)
        except ImportError:
            continue
        # The longest importable prefix decides: a parent without the child
        # means the target does not exist here either, so no shorter prefix is
        # tried.
        return _walk(module, fullname, dotted)
    return None


def _walk(module: Any, fullname: str, dotted: str) -> Any:
    """Walk the rest of *dotted* off *module*; None when it is not there."""
    obj = module
    for _attr in dotted.split(".")[len(fullname.split(".")) :]:
        try:
            obj = getattr(obj, _attr)
        except AttributeError:
            return None
    return obj


def _as_address(value: Any) -> str | None:
    """A channel name, or a comma-joined list of them; None for anything else."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value or None
    if isinstance(value, list | tuple) and value:
        names = [_as_address(item) for item in value]
        if all(isinstance(name, str) for name in names):
            return ", ".join(names)  # type: ignore[arg-type]
    return None


def _chid_name(module_name: str, function: str, chid: Any) -> Any:
    """Ask the already-imported client module to name a channel handle."""
    namer = getattr(sys.modules.get(module_name), function, None)
    return namer(chid) if callable(namer) else None


def _call_or_value(value: Any) -> Any:
    return value() if callable(value) else value


def _find_channel(dotted: str, attr: str, args: tuple, kwargs: dict) -> Any:
    """The channel a refused client call names, spelled the way its client does."""
    root = dotted.split(".")[0]
    if dotted == "epics.ca":
        # put(chid, value, ...); sg_put(gid, chid, value, ...)  # noqa: ERA001 -- a C call signature
        chid = kwargs.get("chid", args[1] if attr == "sg_put" else args[0])
        return _chid_name("epics.ca", "name", chid)
    if dotted == "epicscorelibs.ca.cadef":
        # ca_array_put[_callback](type, count, chid, value, ...)  # noqa: ERA001 -- a C call signature
        return _chid_name(dotted, "ca_name", args[2])
    if dotted == "epics.PV":
        return args[0].pvname
    if root == "p4p":
        # Context.put(self, name, values, ...); the Context's own ``name`` is
        # the provider, not a channel.
        return kwargs.get("name", args[1] if len(args) > 1 else None)
    if dotted == "pvaccess.Channel":
        return args[0].getName()
    if dotted == "pvaccess.CaIoc":
        # putField/dbpf(name, value); iocInit and start name no record.
        return args[1] if len(args) > 1 else None
    if root == "pvaccess":
        # A MultiChannel keeps the names it was built from to itself.
        return None
    if root == "caproto":
        if dotted.endswith(".PV"):
            return args[0].name
        if dotted.endswith(".Batch"):
            return args[1].name
    if root in ("tango", "PyTango"):
        proxy = args[0]
        if dotted.endswith("AttributeProxy"):
            return _call_or_value(proxy.name)
        owner = proxy.dev_name() if hasattr(proxy, "dev_name") else proxy.get_name()
        target = args[1] if len(args) > 1 else kwargs.get("attr_name")
        attribute = target if isinstance(target, str) else getattr(target, "name", None)
        return f"{owner}/{attribute}" if isinstance(attribute, str) else owner
    if root in ("asyncua", "opcua"):
        return _opcua_target(dotted, attr, args, kwargs)
    # Module-level puts (pyepics caput, aioca, caproto's sync client, doocs4py)
    # take the channel first. Anything else: a bound object that names its
    # channel, else the first argument spelled like one.
    if args and not _as_address(args[0]):
        pvname = getattr(args[0], "pvname", None)
        if _as_address(pvname):
            return pvname
        for candidate in args[1:]:
            if _as_address(candidate):
                return candidate
    if args:
        return args[0]
    for keyword in ("pvname", "pv", "pv_name", "pvs", "name", "address"):
        if keyword in kwargs:
            return kwargs[keyword]
    return None


def _node_id_text(node: Any) -> Any:
    """An OPC UA node, or its NodeId, spelled ``ns=2;s=...``; None otherwise."""
    to_string = getattr(getattr(node, "nodeid", node), "to_string", None)
    return to_string() if callable(to_string) else None


def _opcua_target(dotted: str, attr: str, args: tuple, kwargs: dict) -> Any:
    """The nodes a refused asyncua or python-opcua call names."""
    if dotted.endswith(".Node"):
        # A bound node method: the node is the channel.
        return _node_id_text(args[0])
    if dotted.endswith(".Client"):
        # write_values(self, nodes, values)  # noqa: ERA001 -- a call signature
        nodes = kwargs.get("nodes", args[1] if len(args) > 1 else ())
        return [_node_id_text(node) for node in nodes]
    # The session services: write(self, params), write_attributes(self, nodeids, ...)
    if attr == "write_attributes":
        nodeids = kwargs.get("nodeids", args[1] if len(args) > 1 else ())
        return [_node_id_text(nodeid) for nodeid in nodeids]
    if attr == "write":
        params = kwargs.get("params", args[1] if len(args) > 1 else None)
        return [_node_id_text(item.NodeId) for item in getattr(params, "NodesToWrite", ())]
    if attr in ("send_request", "_send_request"):
        # A request funnel: (self, request, ...); the nodes sit in the request's Parameters.
        request = kwargs.get("request", args[1] if len(args) > 1 else None)
        params = getattr(request, "Parameters", None)
        for field in ("NodesToWrite", "NodesToDelete"):
            items = getattr(params, field, None)
            if items:
                return [_node_id_text(item.NodeId) for item in items]
    return None


def _request_kind(
    request: Any,
    ua_module: str,
    write_requests: Mapping[str, int],
    call_requests: Mapping[str, int],
) -> str:
    """The service a request handed to an OPC UA funnel asks for.

    ``"write"`` or ``"call"`` when its class, or any class it derives from, is
    named in *write_requests* or *call_requests*, or when its ``TypeId`` carries
    one of their encoding ids, which is what the server reads off the wire.
    ``"other"`` only for a request of one of the client's own classes, found by
    identity in *ua_module* (``asyncua.ua``), whose ``TypeId`` is a standard
    numeric id in neither table. Anything else is ``"unreadable"``: a class
    built in the script can answer this check one way and serialise another.
    """
    try:
        cls = type(request)
        names = {klass.__name__ for klass in cls.__mro__}
        if any(name in write_requests for name in names):
            return "write"
        if any(name in call_requests for name in names):
            return "call"
        ua = sys.modules.get(ua_module)
        if ua is None or getattr(ua, cls.__name__, None) is not cls:
            return "unreadable"
        type_id = request.TypeId
        identifier = type_id.Identifier
        namespace = type_id.NamespaceIndex
    except Exception:
        return "unreadable"
    if type(identifier) is not int or type(namespace) is not int or namespace != 0:
        return "unreadable"
    if identifier in write_requests.values():
        return "write"
    if identifier in call_requests.values():
        return "call"
    return "other"


def _derive_address(dotted: str, attr: str, args: tuple, kwargs: dict) -> str:
    """The channel a refused put was aimed at, or ``<unknown>``.

    Never raises: the refusal must happen whatever the arguments look like.
    """
    try:
        found = _find_channel(dotted, attr, args, kwargs)
    except Exception:
        found = None
    return _as_address(found) or "<unknown>"


def _door_is_open() -> bool:
    """Whether a connector opened the write door around this call.

    Imported on each call, not at install: this module must stay importable,
    and installable, where ``osprey_connectors`` is not. Without it no
    connector exists to open the door, so the door is closed.
    """
    try:
        from osprey_connectors.control_system.write_door import door_is_open
    except Exception:
        return False
    return bool(door_is_open())


def _raw_write_refusal(marker: str, address: str) -> Exception:
    """The error a refused raw put raises.

    ``ChannelWriteBlockedError(RAW_CLIENT_WRITE)`` where ``osprey_connectors``
    is importable; a stdlib ``RuntimeError`` carrying *marker* where it is not,
    so a run without the package still refuses, recognisably.
    """
    try:
        from osprey_connectors.errors import (
            ChannelWriteBlockedError,
            raw_client_write_message,
        )
    except Exception:
        return RuntimeError(
            f"{marker}: write to '{address}' bypassed the reference monitor. "
            "Use osprey.runtime.write_channel(address, value) or "
            "osprey.runtime.write_channels({address: value, ...}) so limits and "
            "approval apply."
        )
    return ChannelWriteBlockedError(address, "RAW_CLIENT_WRITE", raw_client_write_message(address))


def _client_refusal(*, package: str | None = None, library: str | None = None) -> Exception:
    """The error a refused client import or library load raises.

    Imported on each refusal: this module is stdlib-only at module scope.
    """
    from osprey_connectors.errors import ClientLibraryRefusedError

    return ClientLibraryRefusedError(package=package, library=library)


def _matches_stem(basename: str, stem: str) -> bool:
    """Whether *basename* is a build of the library *stem* names.

    Case folded: the basename equals the stem, or continues it with ``.`` or
    ``-``. ``libca.so.3.15`` and ``libca.3.15.dylib`` are ``libca``;
    ``libcairo.so`` is not.
    """
    basename = basename.casefold()
    stem = stem.casefold()
    return basename == stem or basename.startswith((f"{stem}.", f"{stem}-"))


def _client_library(name: Any, stems: Iterable[str]) -> str | None:
    """The basename under which *name* is a client library, or None.

    Both the name as given and, where it is a path that exists, the file it
    resolves to are checked, so neither a symlink to ``libca`` nor a link named
    after it gets through.
    """
    if name is None:
        return None
    try:
        path: str = os.fsdecode(name)
    except TypeError:
        return None
    candidates = [os.path.basename(path)]
    if os.path.exists(path):
        candidates.append(os.path.basename(os.path.realpath(path)))
    for basename in candidates:
        if any(_matches_stem(basename, stem) for stem in stems):
            return basename
    return None


def _library_label(name: Any) -> str:
    """How a refusal names a library that loaded under *name*."""
    if name is None:
        return "<process>"
    try:
        return os.path.basename(os.fsdecode(name)) or str(name)
    except TypeError:
        return repr(name)


class _LoaderPolicy:
    """What a gated shared-library loader checks around the original load.

    ``before(name)`` runs first and raises to refuse the load. ``after(name,
    handle, close)``, where set, inspects what loaded and raises to refuse it,
    calling ``close()`` first so a refused library is not left open.
    """

    __slots__ = ("after", "before")

    def __init__(
        self,
        before: Callable[[Any], None],
        after: Callable[[Any, Any, Callable[[], None]], None] | None = None,
    ) -> None:
        self.before = before
        self.after = after


def _gated_load(original: Callable[..., Any], *, policy: _LoaderPolicy) -> Callable[..., Any]:
    """Gate a ``ctypes`` loader shaped like ``_ctypes.dlopen(name, mode)``.

    The original returns the library as an integer handle. A loader that is
    already a gate is returned as it is, whichever mode installed it.
    """
    if getattr(original, _LOADER_GATE_ATTR, False):
        return original

    def _osprey_gated_load(name: Any, *args: Any, **kwargs: Any) -> Any:
        policy.before(name)
        handle = original(name, *args, **kwargs)
        if policy.after is not None:

            def _close() -> None:
                try:
                    import _ctypes  # noqa: PLC2701 - the C module ctypes.CDLL loads through

                    _ctypes.dlclose(handle)
                except Exception:
                    pass

            policy.after(name, handle, _close)
        return handle

    setattr(_osprey_gated_load, _LOADER_GATE_ATTR, True)
    return _osprey_gated_load


def _gated_ffi_load(original: Callable[..., Any], *, policy: _LoaderPolicy) -> Callable[..., Any]:
    """Gate a loader shaped like cffi's ``FFI.dlopen(self, name, flags=0)``.

    The original returns the library as an object whose attributes are its
    declared symbols. A loader that is already a gate is returned as it is.
    """
    if getattr(original, _LOADER_GATE_ATTR, False):
        return original

    def _osprey_gated_ffi_load(self: Any, name: Any, *args: Any, **kwargs: Any) -> Any:
        policy.before(name)
        lib = original(self, name, *args, **kwargs)
        if policy.after is not None:

            def _close() -> None:
                with contextlib.suppress(Exception):
                    self.dlclose(lib)

            policy.after(name, lib, _close)
        return lib

    setattr(_osprey_gated_ffi_load, _LOADER_GATE_ATTR, True)
    return _osprey_gated_ffi_load


def _refusal_text(texts: Mapping[str, str], dotted: str, attr: str) -> str | None:
    """The text keyed by the longest dotted prefix of ``dotted.attr``."""
    parts = f"{dotted}.{attr}".split(".")
    for cut in range(len(parts), 0, -1):
        text = texts.get(".".join(parts[:cut]))
        if text:
            return text
    return None


def _preserving_descriptor(
    owner: Any, attr: str, original: Any, build: Callable[[Any], Any]
) -> Any:
    """Build a replacement for *original* that binds the way it did.

    A ``staticmethod`` or ``classmethod`` looked up on its class comes back as
    a plain or bound function; setting a plain function in its place would
    bind the instance as a first argument it never took. Such a row is
    rebuilt around the underlying function and re-wrapped in its descriptor.
    """
    if isinstance(owner, type):
        try:
            static = inspect.getattr_static(owner, attr)
        except AttributeError:
            static = None
        if isinstance(static, staticmethod | classmethod):
            if getattr(static.__func__, _ARMED_ATTR, False):
                return static
            return type(static)(build(static.__func__))
    if getattr(original, _ARMED_ATTR, False):
        return original
    return build(original)


def _patch_rows(
    label: str,
    eager_targets: Rows,
    deferred_targets: Rows,
    replacement: Replacement,
) -> None:
    """Replace every attribute the rows name, now or when its module imports.

    *replacement* is called as ``replacement(dotted, attr, original, owner)``
    for the attribute itself, for its defining module's spelling and for every
    verb of the pvaPy sweep, and returns what goes in the original's place.
    """

    def _patch_row(dotted: str, attrs: Iterable[str], obj: Any) -> None:
        """Replace every attribute of one row on the object it resolved to."""
        try:
            for attr in attrs:
                if not hasattr(obj, attr):
                    continue
                original = getattr(obj, attr)
                setattr(obj, attr, replacement(dotted, attr, original, obj))
                # A re-export leaves a second spelling behind that no table can
                # name for every binding. Follow the original back to the module
                # that defined it and replace it there too. The identity check is
                # what makes this safe to run generically: ``__module__`` and
                # ``__name__`` are metadata a decorator or a rebind can leave
                # pointing at a module holding something else entirely, and
                # replacing an attribute on a name match alone could silently
                # refuse an unrelated read.
                try:
                    home = sys.modules.get(getattr(original, "__module__", None))  # type: ignore[arg-type]
                    name = getattr(original, "__name__", None)
                    if (
                        home is not None
                        and isinstance(name, str)
                        and getattr(home, name, None) is original
                    ):
                        setattr(home, name, replacement(dotted, attr, original, home))
                except Exception as home_error:
                    # Secondary, best-effort step: the attribute the table names
                    # is already replaced. A failure here — an unhashable
                    # ``__module__``, a module ``__getattr__`` that raises — must
                    # name the attribute and let the REST of the row be patched,
                    # so it is caught here rather than at the row level.
                    print(f"⚠️  {label} ({dotted}.{attr}) defining-module step failed: {home_error}")  # noqa: T201 -- the warning goes to the guarded run's output
            # pvaPy spells one typed setter per scalar and array type
            # (putDouble, putScalarArray, ...). Enumerating them would go stale
            # against the binding; the prefix will not. Three writes sit outside
            # that prefix — asyncPut, parsePut and parsePutGet — and they reach
            # the machine exactly as the rest do, so they are swept with them.
            if dotted == "pvaccess.Channel":
                for attr in dir(obj):
                    if attr.startswith(("put", "asyncPut", "parsePut")):
                        setattr(obj, attr, replacement(dotted, attr, getattr(obj, attr), obj))
        except Exception as guard_error:
            # A target that cannot be patched must not stop the ones after it,
            # and the operator needs to know which one.
            print(f"⚠️  {label} ({dotted}) failed: {guard_error}")  # noqa: T201 -- the warning goes to the guarded run's output

    # The eager rows are resolved before the loader is gated, in table order,
    # because a client module may load a shared library while it executes:
    # ``epicscorelibs.ca.cadef`` loads ``libca`` through ``ctypes.CDLL`` in its
    # module body, and that row precedes the ``ctypes`` rows.
    for dotted, attrs in eager_targets:
        try:
            obj = _resolve(dotted)
        except Exception as guard_error:
            print(f"⚠️  {label} ({dotted}) failed: {guard_error}")  # noqa: T201 -- the warning goes to the guarded run's output
            continue
        if obj is None:
            continue
        _patch_row(dotted, attrs, obj)

    # The deferred rows wait for the script's own import. Each row is indexed
    # under every module prefix of its dotted name, so it is reconsidered as
    # each module on its path finishes executing; a key that never names a
    # module simply never fires.
    rows_by_module: dict[str, list[tuple[str, Iterable[str]]]] = {}
    for dotted, attrs in deferred_targets:
        parts = dotted.split(".")
        for cut in range(1, len(parts) + 1):
            rows_by_module.setdefault(".".join(parts[:cut]), []).append((dotted, attrs))

    def _patch_module(fullname: str, module: Any) -> None:
        for dotted, attrs in rows_by_module.get(fullname, ()):
            obj = _walk(module, fullname, dotted)
            if obj is not None:
                _patch_row(dotted, attrs, obj)

    class _OspreyGuardLoader:
        """Run the located loader, then replace the writes its module defines."""

        _osprey_readonly_guard = True

        def __init__(self, loader: Any) -> None:
            self._osprey_loader = loader

        def create_module(self, spec: Any) -> Any:
            return self._osprey_loader.create_module(spec)

        def exec_module(self, module: Any) -> None:
            self._osprey_loader.exec_module(module)
            try:
                _patch_module(module.__name__, module)
            except Exception as error:
                print(f"⚠️  {label} ({module.__name__}) failed: {error}")  # noqa: T201 -- the warning goes to the guarded run's output

        def __getattr__(self, name: str) -> Any:
            # Everything else a loader answers (get_code, is_package,
            # get_source, ...) is the located loader's answer.
            if name == "_osprey_loader":
                raise AttributeError(name)
            return getattr(self._osprey_loader, name)

    class _OspreyGuardFinder:
        """Wrap the loader of every module a deferred write target lives in."""

        _osprey_readonly_guard = True

        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname not in rows_by_module:
                return None
            for finder in sys.meta_path:
                # Every guard finder is skipped, not only this one: two guards
                # delegating to each other would never return.
                if getattr(finder, _GUARD_ATTR, False):
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            # A namespace package or a legacy loader carries no write target's
            # definition; wrapping it would change how the module is created.
            if (
                loader is not None
                and hasattr(loader, "exec_module")
                and not getattr(loader, _GUARD_ATTR, False)
            ):
                spec.loader = _OspreyGuardLoader(loader)
            return spec

    sys.meta_path.insert(0, _OspreyGuardFinder())
    for name in list(sys.modules):
        if name in rows_by_module:
            module = sys.modules.get(name)
            if module is not None:
                _patch_module(name, module)


def _install_readonly(
    *,
    eager_targets: Rows,
    deferred_targets: Rows,
    refusal: str,
    load_refusal: str,
) -> None:
    """Refuse every write entry point in the tables, and every escape route."""
    # A warm-up that raises fails the install: a gate that skipped one would
    # refuse the lookup later, inside an innocent import.
    for _label, warm in _STDLIB_WARMUPS:
        warm()

    def _osprey_readonly_refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(refusal)

    # Every load after install refuses, through ``ctypes`` and cffi alike, so
    # neither refuser holds a loader it could hand back. Each is shaped like the
    # rows it replaces, so the refusal names the library the call asked for.
    def _osprey_refused_load(name: Any = None, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(load_refusal.format(library=_library_label(name)))

    def _osprey_refused_ffi_load(_self: Any, name: Any = None, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(load_refusal.format(library=_library_label(name)))

    setattr(_osprey_refused_load, _LOADER_GATE_ATTR, True)
    setattr(_osprey_refused_ffi_load, _LOADER_GATE_ATTR, True)

    def _osprey_gated_symbol(self: Any, name_or_ordinal: Any) -> Any:
        # ``CDLL.__getitem__``, restated rather than wrapped so the original is
        # not left in a closure. ``__getattr__`` resolves through it, so both
        # ``handle.ca_array_put`` and ``handle["ca_array_put"]`` refuse, on
        # every handle — ``ctypes.pythonapi`` included, which resolves libca's
        # symbols once libca is loaded ``RTLD_GLOBAL``.
        _name = name_or_ordinal
        if isinstance(_name, bytes):
            _name = _name.decode("utf-8", errors="replace")
        if _name in _HANDLE_PUT_SYMBOLS:
            _osprey_readonly_refuse()
        _func = self._FuncPtr((name_or_ordinal, self))
        if not isinstance(name_or_ordinal, int):
            _func.__name__ = name_or_ordinal
        return _func

    def _readonly_replacement(dotted: str, attr: str, _original: Any, _owner: Any) -> Any:
        row = (dotted, attr)
        if row in _CTYPES_LOADER_ROWS:
            return _osprey_refused_load
        if row in _FFI_LOADER_ROWS:
            return _osprey_refused_ffi_load
        if row == _SYMBOL_LOOKUP_ROW:
            return _osprey_gated_symbol
        return _osprey_readonly_refuse

    _patch_rows("readonly guard", eager_targets, deferred_targets, _readonly_replacement)


def _opened_on_pva(pva: Any, args: tuple) -> bool:
    """Whether a pvaPy constructor call that succeeded opened PVAccess.

    pvaPy takes the provider as an optional second positional argument, and
    no keyword, and defaults to PVAccess without one. *pva* is the binding's
    own ``PVA``, captured when the constructor was patched, so a script that
    rebinds ``pvaccess.PVA`` changes nothing here. The type is compared
    exactly because the binding accepts a subclass of its provider enum, and a
    subclass holding ``CA`` can claim to equal anything.
    """
    if len(args) == 1:
        return True
    return len(args) == 2 and type(args[1]) is type(pva) and args[1] == pva


def _install_armed(
    *,
    blocked_targets: Rows,
    rpc_targets: Rows,
    refuse_rpc: bool,
    marker: str,
    rpc_refusals: Mapping[str, str],
    ca_provider_targets: Rows = (),
    request_targets: Rows = (),
    write_requests: Mapping[str, int] | None = None,
    call_requests: Mapping[str, int] | None = None,
) -> None:
    """Refuse raw client puts the door did not let through; optionally rpc."""
    if not isinstance(marker, str) or not marker:
        raise ValueError("armed mode needs a non-empty refusal marker")
    blocked = tuple((dotted, tuple(attrs)) for dotted, attrs in blocked_targets)
    rpc = tuple((dotted, tuple(attrs)) for dotted, attrs in rpc_targets) if refuse_rpc else ()

    # Every rpc row must know its refusal before anything is patched: a row
    # left without one would be a refusal that says nothing.
    rpc_texts: dict[tuple[str, str], str] = {}
    for dotted, attrs in rpc:
        for attr in attrs:
            text = _refusal_text(rpc_refusals, dotted, attr)
            if text is None:
                raise ValueError(f"armed mode has no rpc refusal text for {dotted}.{attr}")
            rpc_texts[(dotted, attr)] = text
    # A request row answers a method call the way the rpc rows do, so it needs
    # the same text, found the same way.
    requests = tuple((dotted, tuple(attrs)) for dotted, attrs in request_targets)
    write_request_ids = dict(write_requests or {})
    call_request_ids = dict(call_requests or {})
    request_texts: dict[tuple[str, str], str | None] = {}
    for dotted, attrs in requests:
        for attr in attrs:
            text = _refusal_text(rpc_refusals, dotted, attr) if refuse_rpc else None
            if refuse_rpc and text is None:
                raise ValueError(f"armed mode has no rpc refusal text for {dotted}.{attr}")
            request_texts[(dotted, attr)] = text
    # A provider row is patched with its constructor, which is what records the
    # provider each channel was opened on.
    provider = tuple((dotted, ("__init__", *attrs)) for dotted, attrs in ca_provider_targets)
    provider_owners = {dotted for dotted, _attrs in provider}
    blocked_rows = {(dotted, attr) for dotted, attrs in blocked for attr in attrs}
    blocked_owners = {dotted for dotted, _attrs in blocked}
    logger = logging.getLogger(_LOGGER_NAME)

    # Channels opened on PVAccess, keyed by ``id`` and held weakly, so an entry
    # leaves with its channel. A lookup checks the entry IS the channel asked
    # about: keying by identity rather than by the channel itself means a
    # subclass's ``__eq__``/``__hash__`` cannot make one channel answer for
    # another.
    pva_channels: Any = weakref.WeakValueDictionary()

    def _is_pva(channel: Any) -> bool:
        return pva_channels.get(id(channel)) is channel

    def _recording_init(dotted: str, original: Any) -> Any:
        # Read now, while the client module is being patched and before the
        # script holds it.
        pva = getattr(sys.modules.get(dotted.split(".")[0]), "PVA", None)

        def _osprey_armed_init(self: Any, *args: Any, **kwargs: Any) -> Any:
            # Forgotten first: a channel constructed again is trusted only for
            # the provider the new call names, and not at all if it fails.
            pva_channels.pop(id(self), None)
            result = original(self, *args, **kwargs)
            if _opened_on_pva(pva, args):
                pva_channels[id(self)] = self
            return result

        return _osprey_armed_init

    def _blocked(dotted: str, attr: str, original: Any) -> Any:
        def _refuse(args: tuple, kwargs: dict) -> Exception:
            error = _raw_write_refusal(marker, _derive_address(dotted, attr, args, kwargs))
            # Logged before it is raised: a refusal raised inside a client
            # callback can be swallowed by the client, and must still be seen.
            logger.warning("%s", error)
            return error

        if inspect.iscoroutinefunction(original):

            async def _osprey_armed_put(*args: Any, **kwargs: Any) -> Any:
                if _door_is_open():
                    return await original(*args, **kwargs)
                raise _refuse(args, kwargs)

        else:

            def _osprey_armed_put(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
                if _door_is_open():
                    return original(*args, **kwargs)
                raise _refuse(args, kwargs)

        return _osprey_armed_put

    def _provider_gated(dotted: str, attr: str, original: Any) -> Any:
        refuse = _blocked(dotted, attr, original)

        def _osprey_armed_put(*args: Any, **kwargs: Any) -> Any:
            if args and _is_pva(args[0]):
                return original(*args, **kwargs)
            return refuse(*args, **kwargs)

        return _osprey_armed_put

    def _request_gated(dotted: str, attr: str, original: Any) -> Any:
        refuse = _blocked(dotted, attr, original)
        call_text = request_texts[(dotted, attr)]
        ua_module = dotted.split(".")[0] + ".ua"

        def _answer(args: tuple, kwargs: dict) -> str:
            """``"pass"``, ``"call"`` (refuse with the rpc text) or ``"block"``."""
            request = kwargs.get("request", args[1] if len(args) > 1 else None)
            kind = _request_kind(request, ua_module, write_request_ids, call_request_ids)
            if kind == "other" or (kind == "call" and call_text is None):
                return "pass"
            return "call" if kind == "call" else "block"

        if inspect.iscoroutinefunction(original):

            async def _osprey_armed_request(*args: Any, **kwargs: Any) -> Any:
                answer = _answer(args, kwargs)
                if answer == "pass":
                    return await original(*args, **kwargs)
                if answer == "call":
                    raise RuntimeError(call_text)
                return await refuse(*args, **kwargs)

        else:

            def _osprey_armed_request(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
                answer = _answer(args, kwargs)
                if answer == "pass":
                    return original(*args, **kwargs)
                if answer == "call":
                    raise RuntimeError(call_text)
                return refuse(*args, **kwargs)

        return _osprey_armed_request

    def _refused_rpc(text: str) -> Any:
        def _osprey_armed_rpc_refuse(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(text)

        return _osprey_armed_rpc_refuse

    def _armed_replacement(dotted: str, attr: str, original: Any, owner: Any) -> Any:
        rpc_text = rpc_texts.get((dotted, attr))
        by_request = (dotted, attr) in request_texts
        by_provider = dotted in provider_owners
        # The owner fallback is the pvaPy sweep's: its verbs are blocked with
        # the row that named the class.
        if (
            rpc_text is None
            and not by_request
            and not by_provider
            and (dotted, attr) not in blocked_rows
            and dotted not in blocked_owners
        ):
            return original

        def marked(function: Any) -> Any:
            if rpc_text is not None:
                new = _refused_rpc(rpc_text)
            elif by_request:
                new = _request_gated(dotted, attr, function)
            elif by_provider and attr == "__init__":
                new = _recording_init(dotted, function)
            elif by_provider:
                new = _provider_gated(dotted, attr, function)
            else:
                new = _blocked(dotted, attr, function)
            setattr(new, _ARMED_ATTR, True)
            for meta in ("__name__", "__qualname__", "__doc__"):
                with contextlib.suppress(Exception):
                    setattr(new, meta, getattr(function, meta))
            return new

        return _preserving_descriptor(owner, attr, original, marked)

    # Every row is deferred: an armed script may import any client, so the
    # rows are replaced as their module finishes importing (or now, when it
    # already has), and a client the script never imports is never loaded.
    _patch_rows("armed raw-put block", (), blocked + rpc + provider + requests, _armed_replacement)


def _install_no_client(
    *,
    denied_packages: Iterable[str],
    library_names: Iterable[str],
    library_symbols: Iterable[str],
    loader_targets: Rows,
) -> None:
    """Refuse every client package at import and every client library at load."""
    import _ctypes  # noqa: PLC2701 - the C module ctypes.CDLL loads through
    import ctypes

    denied = frozenset(denied_packages)
    stems = tuple(library_names)
    symbols = tuple(library_symbols)

    # A client already loaded cannot be unloaded, so a process holding one
    # cannot be made to hold none.
    loaded = sorted(
        {
            name.split(".")[0]
            for name, module in list(sys.modules.items())
            if module is not None and name.split(".")[0] in denied
        }
    )
    if loaded:
        raise _client_refusal(package=loaded[0])

    def _exports_a_client_symbol(handle: Any) -> bool:
        dlsym = getattr(_ctypes, "dlsym", None)
        if dlsym is None:
            return False
        for symbol in symbols:
            try:
                dlsym(handle, symbol)
            except Exception:
                continue
            return True
        return False

    def _refuse_by_name(name: Any) -> None:
        library = _client_library(name, stems)
        if library is not None:
            raise _client_refusal(library=library)

    def _refuse_by_dlsym(name: Any, handle: Any, close: Callable[[], None]) -> None:
        if _exports_a_client_symbol(handle):
            close()
            raise _client_refusal(library=_library_label(name))

    def _refuse_by_declared_symbol(name: Any, lib: Any, close: Callable[[], None]) -> None:
        for symbol in symbols:
            try:
                getattr(lib, symbol)
            except Exception:
                continue
            close()
            raise _client_refusal(library=_library_label(name))

    ctypes_policy = _LoaderPolicy(_refuse_by_name, _refuse_by_dlsym)
    ffi_policy = _LoaderPolicy(_refuse_by_name, _refuse_by_declared_symbol)

    def _ffi_replacement(_dotted: str, _attr: str, original: Any, _owner: Any) -> Any:
        # A deferred loader row is shaped like cffi's ``FFI.dlopen``.
        return _gated_ffi_load(original, policy=ffi_policy)

    # Every ``ctypes`` spelling — ``CDLL``, ``PyDLL``, ``cdll.LoadLibrary``,
    # ``cdll.<name>`` — loads through the module-global ``ctypes._dlopen``;
    # ``_ctypes`` is the binding a script can reach without ``ctypes``.
    ctypes._dlopen = _gated_load(ctypes._dlopen, policy=ctypes_policy)  # type: ignore[attr-defined]
    for attr in ("dlopen", "LoadLibrary"):
        if hasattr(_ctypes, attr):
            setattr(_ctypes, attr, _gated_load(getattr(_ctypes, attr), policy=ctypes_policy))
    _patch_rows("no-client block", (), loader_targets, _ffi_replacement)

    class _OspreyNoClientFinder:
        """Refuse the import of every denied package and its submodules."""

        # The other guards' finders skip this one rather than delegate to it.
        _osprey_readonly_guard = True

        def find_spec(self, fullname: str, _path: Any, _target: Any = None) -> Any:
            package = fullname.split(".")[0]
            if package in denied:
                raise _client_refusal(package=package)
            return None

    # Placed after the loader rows' finder, so this one is consulted first.
    sys.meta_path.insert(0, _OspreyNoClientFinder())


def install(mode: str, **contract: Any) -> None:
    """Install the raw-put block in *mode*, in this process.

    Every row is a ``(dotted, attrs)`` pair. Failing to patch one target prints
    a warning naming it and moves on to the next; an absent target is silent.

    ``"readonly"`` takes ``eager_targets``, ``deferred_targets``, ``refusal``
    and ``load_refusal``. *eager_targets* are resolved and refused now;
    *deferred_targets* are refused when their module is imported (or now, when
    it already is). A refused call raises ``RuntimeError(refusal)``; a refused
    shared-library load raises ``RuntimeError`` with *load_refusal* formatted
    with ``library``, the basename the load asked for (``<process>`` for the
    process itself).

    ``"armed"`` takes ``blocked_targets``, ``rpc_targets``, ``refuse_rpc``,
    ``marker``, ``rpc_refusals``, ``ca_provider_targets``, ``request_targets``,
    ``write_requests`` and ``call_requests``. A blocked row
    calls through while a connector holds the write door open; otherwise it
    logs a warning and raises ``ChannelWriteBlockedError`` with reason
    ``RAW_CLIENT_WRITE`` — or, where
    ``osprey_connectors`` is not importable, ``RuntimeError`` carrying
    *marker*. With *refuse_rpc*, each rpc row raises ``RuntimeError`` with the
    text *rpc_refusals* keys under the longest dotted prefix of ``dotted.attr``;
    without it the rpc rows are left alone. An optional ``ca_provider_targets``
    names pvaPy-shaped classes whose puts are refused like a blocked row unless
    the channel was constructed on PVAccess, which calls through. An optional
    ``request_targets`` names OPC UA request funnels, answered per call by the
    request they are handed (:func:`_request_kind`): a request for a service
    in *write_requests* is refused like a blocked row, one in *call_requests*
    like an rpc row, an unidentifiable one like a blocked row, and any other
    calls through. Nothing else is touched.

    ``"no_client"`` takes ``denied_packages``, ``library_names``,
    ``library_symbols`` and ``loader_targets``. Importing a
    module whose top-level package is in *denied_packages* raises
    ``ClientLibraryRefusedError`` with reason ``RAW_CLIENT_IMPORT``, and so
    does the install when one is already imported. Loading a shared library
    raises the same error when its basename matches a stem in
    *library_names*, before it loads, or when it exports a symbol in
    *library_symbols*, after it loads and is closed again. The ``ctypes``
    loaders are gated, and so is every ``(dotted, attrs)`` row in
    *loader_targets*, when its module is imported (or now, when it already
    is).
    """
    if mode == "readonly":
        _install_readonly(**contract)
    elif mode == "armed":
        _install_armed(**contract)
    elif mode == "no_client":
        _install_no_client(**contract)
    else:
        raise ValueError(f"unknown raw-put block mode: {mode!r}")
