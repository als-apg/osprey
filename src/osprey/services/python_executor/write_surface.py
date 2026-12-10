"""The one table of Python entry points that reach a control system.

Every gate that has to answer "is this a control-system write?" for *Python
source* reads this module rather than spelling a client library's name itself:

* the readonly runtime guard emitted into the execution subprocess
  (:mod:`osprey.services.python_executor.execution.wrapper`) patches every
  entry point here with a refusing function;
* the readonly import denylist
  (:mod:`osprey.services.python_executor.analysis.safety_checks`) is derived
  from :data:`_CLIENT_WRITE_TARGETS` — the two can no longer drift apart,
  because there is only one producer;
* the write-surface section of ``docs/source/architecture/python-executor.rst``
  is written from it.

A row is resolved by finding the module on its dotted path and walking
attributes from there, so a module (``epics``), a module attribute
(``epics.ca``) and a class (``p4p.client.thread.Context``) are all spelled the
same way. A client or escape row is resolved by importing that prefix before
the run starts; a framework row waits for the script's own import. Attributes
that do not exist on the resolved object are skipped, which is what makes
listing several client flavours free: an uninstalled or older library simply
contributes nothing. Over-listing is therefore safe and under-listing is not.
A framework row costs nothing until the library is imported, so over-listing
is free for that group without qualification.

Patching the object in ``sys.modules`` — rather than inspecting the source —
is what makes the guard immune to spelling. ``importlib.import_module("epics")``,
``from epics import caput as _w`` and ``getattr(epics, "ca" + "put")`` all end
up holding the refusing function, because they all resolve through the one
module object the guard mutates.

The floor of that technique is the Python name. An object that cannot be
re-pointed from Python is out of its reach: the immutable C-extension type
``p4p._p4p.ClientOperation`` is one such floor, and it deliberately has **no
row** in the table below. The type refuses ``setattr``, so it cannot be
patched; the two names that hand it out cannot be patched either without
breaking reads, because ``p4p/client/raw.py`` subclasses the type at
import time and resolves the subclass — the *same* object — for ``get`` as well
as for ``put`` and ``rpc``. Refusing those names would refuse every PVAccess
read, which is the path readonly mode exists to keep open. That route is
covered instead by refusing the ``p4p`` import outright in a readonly run and by
the ``p4p.client.*.Context`` ``put``/``rpc`` rows, which refuse the write calls
in any process that already holds the library. So readonly enforcement for
Channel Access and PVAccess rests on the Python layer named below together with
the import denylist, the connector's own refusal of ``write_channel`` and the
read-only network posture — not on the C objects themselves.

PyTango has a floor of the same shape. Its ``Group`` is a Python class wrapping
a C++ group it keeps at ``self._Group__group``, and that C++ class is reachable
from the module namespace as ``tango.group._RealGroup`` — so
``tango.group._RealGroup("all").write_attribute_asynch(...)`` writes past the
Python-level ``Group`` refusals. It has no row for the same reason
``p4p._p4p.ClientOperation`` has none: it is a C-extension type carrying the
group's reads as well as its writes, so it cannot be re-pointed from Python and
refusing it would refuse reading a group at all. A readonly run is covered
because ``tango`` cannot be imported there; an armed run's group
refusals sit on the Python class only.

asyncua sends every service call, reads included, through one request funnel
(``UaSession._send_request``, ``UaClient._send_request`` and the socket
protocol's ``send_request`` and ``_send_request``), and that funnel takes any
request object. It has no row in the table, because refusing it would refuse
every read; an armed run answers it per call instead, by the service the
request asks for (:data:`_ARMED_BY_REQUEST`). A hand-built write request is
refused like a blocked row, and a method call like the ``call`` rows. python-opcua's socket client is
answered the same way. Below the funnel, hand-encoded bytes written to the
socket transport stay open. A readonly run is covered because ``asyncua``
cannot be imported there.

The table is split three ways because the three groups are answered
differently by the *static* import check:

* :data:`_CLIENT_WRITE_TARGETS` — control-system client libraries. A readonly
  run may not even import one: reads go through ``read_channel()``, so an
  import is only ever a route around the write gates.
* :data:`_FRAMEWORK_WRITE_TARGETS` — acquisition frameworks that can drive
  hardware but are also ordinary document/analysis libraries. Their *writes*
  refuse at runtime; their import stays allowed, which is why they are kept
  out of the denylist.
* :data:`_ESCAPE_ROUTES` — routes out of Python that reach a control system
  without importing a client at all.

A readwrite run with writes armed answers a different question for each
client entry point: whether a raw call to it is refused because the connector
is the one route to the machine, is limits-checked because the connector has
no route for it yet (PVAccess), keeps its own split because it is an action
rather than a channel write, or passes because it writes no device at all.
:data:`_ARMED_BLOCKED`, :data:`_ARMED_CHECKED`, :data:`_ARMED_RPC` and
:data:`_ARMED_PASSED` partition :data:`_CLIENT_WRITE_TARGETS` by that answer,
each entry with its reason, so "which client calls an armed run lets through"
has a written answer. One class answers per channel rather than per method: a
pvaPy ``Channel`` opened on Channel Access is refused like a ``caput``, and
only one opened on PVAccess keeps the limits check (:data:`_ARMED_CA_PROVIDER`).
``tests/services/python_executor/execution/test_limits_parity.py`` holds the
partition to the table.
"""

#: Control-system client libraries, as ``(dotted target, attributes)``. Also
#: the producer of :data:`CLIENT_PACKAGES`: a readonly run refuses to
#: import any top-level package named here.
_CLIENT_WRITE_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # --- EPICS Channel Access (pyepics). Not a dependency; guarded in case a
    # user installs it.
    ("epics", ("caput", "caput_many")),
    ("epics.PV", ("put",)),
    ("epics.ca", ("put", "sg_put")),
    # --- EPICS Channel Access (aioca). Not an optional extra: ophyd-async's
    # [ca] backend pulls it into every environment OSPREY builds, so a readonly
    # script can reach ``aioca.caput`` with nothing else installed. The name on
    # the package is a re-export of ``aioca._catools.caput``, so the defining
    # module is listed too: patching only ``aioca`` leaves
    # ``from aioca._catools import caput`` reaching the machine.
    ("aioca", ("caput",)),
    ("aioca._catools", ("caput",)),
    # --- Channel Access (epicscorelibs). The ctypes binding that aioca loads
    # ``libca`` through, so it is a client route in its own right. Listing it
    # also puts ``epicscorelibs`` in :data:`CLIENT_PACKAGES`, so a
    # plain import of it is refused in a readonly run; ``importlib`` gets past
    # that check, which is why both names are refused at runtime too, and the
    # ``libca`` handle under them in :data:`_ESCAPE_ROUTES`. An armed run
    # refuses both names as well — they sit in :data:`_ARMED_BLOCKED`. A
    # user-installed pyepics loads a handle of its own through ``ctypes``
    # rather than this binding; a readonly run refuses that load at the
    # ``ctypes`` rows of :data:`_ESCAPE_ROUTES`.
    ("epicscorelibs.ca.cadef", ("ca_array_put", "ca_array_put_callback")),
    # --- PVAccess (p4p): one client Context per concurrency flavour, plus the
    # server-side SharedPV, which puts values on the wire when it is opened or
    # posted to.
    ("p4p.client.raw.Context", ("put", "rpc")),
    ("p4p.client.thread.Context", ("put", "rpc")),
    ("p4p.client.asyncio.Context", ("put", "rpc")),
    ("p4p.client.cothread.Context", ("put", "rpc")),
    ("p4p.server.raw.SharedPV", ("post", "open")),
    ("p4p.server.thread.SharedPV", ("post", "open")),
    ("p4p.server.asyncio.SharedPV", ("post", "open")),
    # --- Channel Access (caproto) ---
    ("caproto.sync.client", ("write", "read_write_read")),
    ("caproto.threading.client.PV", ("write",)),
    ("caproto.threading.client.Batch", ("write",)),
    ("caproto.asyncio.client.PV", ("write",)),
    # --- PVAccess (pvaPy). Its ``Channel`` carries one typed setter per scalar
    # and array type, so the guards sweep the ``put``, ``asyncPut`` and
    # ``parsePut`` prefixes dynamically rather than enumerating the setters
    # here. One name per family is listed so the table still names the library
    # and so a test that puts back what a guard patched covers all three.
    ("pvaccess.Channel", ("put", "putGet", "asyncPut", "parsePut", "parsePutGet")),
    # ``MultiChannel`` writes a whole list of channels in one call, ``RpcClient``
    # sends an rpc, and the server classes put values on the wire the way p4p's
    # SharedPV does. ``PvaMirrorServer`` inherits ``update`` from ``PvaServer``
    # and is named anyway, so the row survives a binding that stops sharing it.
    # ``CaIoc`` runs an IOC inside the script, and a record of it can carry an
    # output link to a real channel: setting the record, or starting the IOC
    # that scans it, writes that channel.
    ("pvaccess.MultiChannel", ("put", "putAsDoubleArray")),
    ("pvaccess.RpcClient", ("invoke",)),
    ("pvaccess.PvaServer", ("update", "updateUnchecked")),
    ("pvaccess.PvaMirrorServer", ("update", "updateUnchecked")),
    ("pvaccess.CaIoc", ("putField", "dbpf", "iocInit", "start")),
    # --- DOOCS (doocs4py). The client the shipped DOOCS connector writes
    # through (the DOOCS connector ``ConnectorFactory`` builds), so a
    # readonly script on a DOOCS deployment can reach the machine with the one
    # library that deployment is guaranteed to have.
    ("doocs4py", ("set",)),
    # --- Tango. ``command_inout`` is included because a Tango command is an
    # action on the device, not a read — refusing it is the readonly reading.
    # ``PyTango`` is the legacy alias for the same package; when both import,
    # they resolve to the same class object and the second patch is a no-op.
    (
        "tango.DeviceProxy",
        (
            "write_attribute",
            "write_attributes",
            "write_attribute_asynch",
            "write_attributes_asynch",
            "write_read_attribute",
            "write_read_attributes",
            "put_property",
            "command_inout",
            "command_inout_asynch",
        ),
    ),
    # ``Connection`` is where PyTango DEFINES both command spellings;
    # ``DeviceProxy`` only inherits them. Patching the subclass alone installs
    # a shadow and leaves ``tango.Connection.command_inout(proxy, "On")``
    # reaching the device, so the definer carries its own row.
    ("tango.Connection", ("command_inout", "command_inout_asynch")),
    ("tango.AttributeProxy", ("write", "write_asynch", "write_read")),
    # ``Group`` is not a ``Connection`` subclass. It is a separate class with
    # its own commands and its own attribute writes, and a group write fans one
    # value out to every device the group matched.
    (
        "tango.Group",
        (
            "command_inout",
            "command_inout_asynch",
            "write_attribute",
            "write_attribute_asynch",
        ),
    ),
    (
        "PyTango.DeviceProxy",
        (
            "write_attribute",
            "write_attributes",
            "write_read_attribute",
            "command_inout",
        ),
    ),
    # --- OPC UA (asyncua). Every client write ends in a service call on the
    # session: ``Node`` writes and ``Client.write_values`` reach
    # ``UaSession.write`` / ``write_attributes`` (a ``Node`` holds the session,
    # not the ``UaClient``), and ``UaClient`` keeps delegating copies of the
    # same services, which is the spelling the OPC UA connector writes through.
    # The session row is the one every spelling funnels into; the ``Node`` and
    # ``Client`` rows name the channel in a refusal. ``call`` and
    # ``call_method`` invoke an OPC UA method, an action rather than a value
    # write. The node-management and history services edit the server's
    # address space and archive. ``asyncua.sync`` needs no row: its wrappers
    # look the asyncio method up on the wrapped object at call time, so they
    # land on the rows here.
    (
        "asyncua.Node",
        (
            "write_value",
            "set_value",
            "set_data_value",
            "write_attribute",
            "write_params",
            "set_attr_bit",
            "unset_attr_bit",
            "set_writable",
            "set_read_only",
            "write_array_dimensions",
            "write_value_rank",
            "write_data_type_definition",
            "set_event_notifier",
            "history_update",
            "call_method",
        ),
    ),
    ("asyncua.Client", ("write_values", "set_values")),
    (
        "asyncua.client.ua_client.UaClient",
        (
            "write",
            "write_attributes",
            "history_update",
            "add_nodes",
            "add_references",
            "delete_references",
            "delete_nodes",
            "call",
        ),
    ),
    (
        "asyncua.client.ua_session.UaSession",
        (
            "write",
            "write_attributes",
            "history_update",
            "add_nodes",
            "add_references",
            "delete_references",
            "delete_nodes",
            "call",
        ),
    ),
    # --- OPC UA (python-opcua), the deprecated predecessor of asyncua under
    # the import name ``opcua``. Its ``Node`` holds the ``UaClient`` directly,
    # so the ``UaClient`` row is its funnel.
    (
        "opcua.Node",
        (
            "set_value",
            "set_data_value",
            "set_attribute",
            "set_attr_bit",
            "unset_attr_bit",
            "set_writable",
            "set_read_only",
            "set_array_dimensions",
            "set_value_rank",
            "set_event_notifier",
            "call_method",
        ),
    ),
    ("opcua.Client", ("set_values",)),
    (
        "opcua.client.ua_client.UaClient",
        (
            "write",
            "history_update",
            "add_nodes",
            "add_references",
            "delete_references",
            "delete_nodes",
            "call",
        ),
    ),
)

#: Acquisition frameworks that can drive hardware through a client below them.
#: Deliberately NOT in :data:`CLIENT_PACKAGES`: both are also ordinary
#: document and analysis libraries, and a readonly script reading a Tiled
#: catalog or introspecting a device tree has a legitimate reason to import
#: them. What it may not do is *move* anything, so the write entry points
#: refuse at runtime. Being importable is also why their refusals are
#: installed when the script imports the framework rather than ahead of the run.
_FRAMEWORK_WRITE_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # ophyd-async signals: ``set`` is the one method that puts a value on a
    # device, whichever backend is under it. The write-capable signal classes
    # are listed rather than the base ``Signal``, so a read-only ``SignalR``
    # keeps working.
    ("ophyd_async.core.SignalW", ("set",)),
    ("ophyd_async.core.SignalRW", ("set",)),
    ("ophyd_async.core.SignalX", ("trigger",)),
    # Running a plan is how the Bluesky stack moves hardware. Patching
    # ``__call__`` on the class is enough: Python resolves a dunder on the
    # type, so ``RE(plan)`` on any instance lands here.
    ("bluesky.RunEngine", ("__call__",)),
    ("bluesky.run_engine.RunEngine", ("__call__",)),
)

#: Shared-library loaders outside ``ctypes`` that the ``no_client`` block and
#: a readonly run gate, as deferred ``(dotted target, attributes)`` rows:
#: patched when their module is imported.
_CLIENT_LOADER_ROWS: tuple[tuple[str, tuple[str, ...]], ...] = (("cffi.api.FFI", ("dlopen",)),)

#: Routes out of Python. A readonly run has no legitimate use for these:
#: ``import subprocess`` is already refused in every mode by the static import
#: check, so anything reaching the process-spawning surface at runtime got
#: there by an evasion. ``os.fork`` is deliberately absent — forking alone
#: cannot run a new program, and refusing it would break ordinary
#: multiprocessing for no security gain, since the exec half of every
#: fork+exec is refused here.
_ESCAPE_ROUTES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "subprocess",
        (
            "run",
            "Popen",
            "call",
            "check_call",
            "check_output",
            "getoutput",
            "getstatusoutput",
        ),
    ),
    ("_posixsubprocess", ("fork_exec",)),
    # ``os`` re-exports these from ``posix``; patching only ``os`` would leave
    # ``import posix; posix.system(...)`` open, so both modules are swept.
    (
        "os",
        (
            "system",
            "popen",
            "execl",
            "execle",
            "execlp",
            "execlpe",
            "execv",
            "execve",
            "execvp",
            "execvpe",
            "spawnl",
            "spawnle",
            "spawnlp",
            "spawnlpe",
            "spawnv",
            "spawnve",
            "spawnvp",
            "spawnvpe",
            "posix_spawn",
            "posix_spawnp",
        ),
    ),
    (
        "posix",
        (
            "system",
            "popen",
            "execv",
            "execve",
            "posix_spawn",
            "posix_spawnp",
        ),
    ),
    # --- The libca handle epicscorelibs loads in its module body, before the
    # loader below is gated. aioca reads through this handle's read symbols,
    # so the handle stays; the put symbols ``cadef`` already resolved are
    # cached on the instance, past ``__getitem__``, and are closed here by name.
    # ``importlib`` reaches the handle past the static import check.
    (
        "epicscorelibs.ca.cadef.libca",
        ("ca_array_put", "ca_array_put_callback", "ca_sg_array_put"),
    ),
    # --- Loading a shared library sidesteps every Python-level guard above:
    # ``ctypes.CDLL("libca")`` reaches Channel Access without importing a
    # single client package. Every ``ctypes`` spelling — ``CDLL``, ``PyDLL``,
    # ``cdll.LoadLibrary``, ``cdll.libca``, ``cdll._dlltype``, a class bound
    # before the guard — loads through the module-global ``ctypes._dlopen``,
    # which is ``_ctypes.dlopen``; cffi's ``FFI.dlopen`` loads beside it. Every
    # load through them refuses: the one handle a readonly run reads through
    # ``osprey.runtime`` with is the ``cadef`` handle above, loaded at install.
    # ``CDLL.__getitem__`` refuses the put symbols on every handle, the ones
    # loaded before the gate included.
    ("ctypes", ("_dlopen",)),
    ("_ctypes", ("dlopen", "LoadLibrary")),
    ("ctypes.CDLL", ("__getitem__",)),
    *_CLIENT_LOADER_ROWS,
)

#: Every entry point a readonly run refuses. The canonical machine-readable
#: answer to "what counts as a control-system write from Python" — the docs
#: list is written from it, and a library added above needs no other change to
#: be enforced.
_READONLY_WRITE_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    _CLIENT_WRITE_TARGETS + _FRAMEWORK_WRITE_TARGETS + _ESCAPE_ROUTES
)

#: Top-level control-system client packages, derived from
#: :data:`_CLIENT_WRITE_TARGETS` so the list cannot fall behind the guard. Two
#: readers: the executor's static import check refuses a readonly script that
#: imports one, and the ``no_client`` block's finder refuses the import itself
#: in a process that may hold no client at all.
CLIENT_PACKAGES: frozenset[str] = frozenset(
    dotted.split(".")[0] for dotted, _attrs in _CLIENT_WRITE_TARGETS
)

#: Shared-library basename stems the ``no_client`` block refuses to load. A
#: stem matches a basename that equals it or continues with ``.`` or ``-``, case
#: folded, so ``libca.so.3.15`` matches ``libca`` and ``libcairo.so`` does not.
#: ``libca`` and ``ca.dll`` are Channel Access; the rest are PVAccess. The
#: PVAccess libraries are C++ with no stable C symbol, so they are refused by
#: name only. ``libCom`` is EPICS base's OS layer and no client on its own, so
#: it is deliberately absent.
_CLIENT_LIBRARY_NAMES: tuple[str, ...] = (
    "libca",
    "ca.dll",
    "libpvAccess",
    "libpvAccessCA",
    "libpvaClient",
    "libpvxs",
)

#: C symbols only a Channel Access client library exports. A library that
#: loads under another name is refused when it exports any of them.
_CLIENT_LIBRARY_SYMBOLS: tuple[str, ...] = ("ca_context_create", "ca_array_put")

#: Client entry points a run with writes armed refuses: a write reaches the
#: machine through the connector, which checks and records it, so a raw client
#: call is a route around that and is refused whatever value it carries.
_ARMED_BLOCKED: dict[tuple[str, str], str] = {
    ("epics", "caput"): "pyepics channel write; put through the connector instead",
    ("epics", "caput_many"): "pyepics channel writes, one per pair; put through the connector",
    ("epics.PV", "put"): "pyepics channel write on a PV object; put through the connector",
    ("epics.ca", "put"): "the low-level pyepics put every other pyepics spelling reaches",
    ("epics.ca", "sg_put"): (
        "a synchronous-group put: the same channel write, queued until the group is flushed"
    ),
    ("aioca", "caput"): "aioca channel write; the package re-export of the defining coroutine",
    ("aioca._catools", "caput"): (
        "the module that defines aioca's caput; refusing it closes the re-export's second spelling"
    ),
    ("epicscorelibs.ca.cadef", "ca_array_put"): (
        "the ctypes Channel Access put: a value already marshalled into C memory "
        "and an opaque channel handle"
    ),
    ("epicscorelibs.ca.cadef", "ca_array_put_callback"): (
        "the ctypes Channel Access put with a completion callback: the same raw "
        "write as ca_array_put"
    ),
    ("caproto.sync.client", "write"): "caproto channel write",
    ("caproto.sync.client", "read_write_read"): (
        "drives the channel with the value a plain write drives; the reads around "
        "it do not change that"
    ),
    ("caproto.threading.client.PV", "write"): "caproto channel write on a PV object",
    ("caproto.threading.client.Batch", "write"): "caproto channel writes queued on a batch",
    ("caproto.asyncio.client.PV", "write"): "caproto channel write from a coroutine",
    ("doocs4py", "set"): "DOOCS property write; the client the DOOCS connector writes through",
    ("tango.DeviceProxy", "write_attribute"): "Tango attribute write on a device",
    ("tango.DeviceProxy", "write_attributes"): "Tango attribute write on a device",
    ("tango.DeviceProxy", "write_attribute_asynch"): "Tango attribute write on a device",
    ("tango.DeviceProxy", "write_attributes_asynch"): "Tango attribute write on a device",
    ("tango.DeviceProxy", "write_read_attribute"): "Tango attribute write on a device",
    ("tango.DeviceProxy", "write_read_attributes"): "Tango attribute write on a device",
    (
        "PyTango.DeviceProxy",
        "write_attribute",
    ): "Tango attribute write, reached under the legacy PyTango name",
    (
        "PyTango.DeviceProxy",
        "write_attributes",
    ): "Tango attribute write, reached under the legacy PyTango name",
    (
        "PyTango.DeviceProxy",
        "write_read_attribute",
    ): "Tango attribute write, reached under the legacy PyTango name",
    ("tango.AttributeProxy", "write"): "Tango attribute write through the proxy for one attribute",
    (
        "tango.AttributeProxy",
        "write_asynch",
    ): "Tango attribute write through the proxy for one attribute",
    (
        "tango.AttributeProxy",
        "write_read",
    ): "Tango attribute write through the proxy for one attribute",
    (
        "tango.Group",
        "write_attribute",
    ): "Tango attribute write fanned out to every device the group matched",
    (
        "tango.Group",
        "write_attribute_asynch",
    ): "Tango attribute write fanned out to every device the group matched",
    ("pvaccess.MultiChannel", "put"): (
        "pvaPy write to a list of channels, on either provider; put through the connector"
    ),
    ("pvaccess.MultiChannel", "putAsDoubleArray"): (
        "pvaPy write to a list of channels, on either provider; put through the connector"
    ),
    ("pvaccess.CaIoc", "putField"): (
        "sets a record of an in-process IOC, whose output link can write a real channel"
    ),
    ("pvaccess.CaIoc", "dbpf"): (
        "sets a record of an in-process IOC, whose output link can write a real channel"
    ),
    ("pvaccess.CaIoc", "iocInit"): (
        "starts an in-process IOC, whose scanned records can write real channels"
    ),
    ("pvaccess.CaIoc", "start"): (
        "starts an in-process IOC, whose scanned records can write real channels"
    ),
    **{
        ("asyncua.Node", attr): "OPC UA attribute write on a node; put through the connector"
        for attr in (
            "write_value",
            "set_value",
            "set_data_value",
            "write_attribute",
            "write_params",
            "set_attr_bit",
            "unset_attr_bit",
            "set_writable",
            "set_read_only",
            "write_array_dimensions",
            "write_value_rank",
            "write_data_type_definition",
            "set_event_notifier",
        )
    },
    ("asyncua.Node", "history_update"): (
        "rewrites the server's history of a node; the connector has no route for it"
    ),
    ("asyncua.Client", "write_values"): "OPC UA value writes to a list of nodes in one call",
    ("asyncua.Client", "set_values"): "OPC UA value writes to a list of nodes in one call",
    **{
        (owner, attr): (
            "the OPC UA Write service every asyncua write funnels into; "
            "the connector's own write calls through it with the door open"
        )
        for owner in ("asyncua.client.ua_client.UaClient", "asyncua.client.ua_session.UaSession")
        for attr in ("write", "write_attributes")
    },
    **{
        (owner, attr): (
            "edits the server's address space or history, not a channel value; "
            "the connector has no route for it"
        )
        for owner in ("asyncua.client.ua_client.UaClient", "asyncua.client.ua_session.UaSession")
        for attr in (
            "history_update",
            "add_nodes",
            "add_references",
            "delete_references",
            "delete_nodes",
        )
    },
    **{
        ("opcua.Node", attr): "OPC UA attribute write, reached under the legacy python-opcua"
        for attr in (
            "set_value",
            "set_data_value",
            "set_attribute",
            "set_attr_bit",
            "unset_attr_bit",
            "set_writable",
            "set_read_only",
            "set_array_dimensions",
            "set_value_rank",
            "set_event_notifier",
        )
    },
    ("opcua.Client", "set_values"): "OPC UA value writes, reached under the legacy python-opcua",
    ("opcua.client.ua_client.UaClient", "write"): (
        "the OPC UA Write service every python-opcua write funnels into"
    ),
    **{
        ("opcua.client.ua_client.UaClient", attr): (
            "edits the server's address space or history under the legacy python-opcua"
        )
        for attr in (
            "history_update",
            "add_nodes",
            "add_references",
            "delete_references",
            "delete_nodes",
        )
    },
}

#: PVAccess client puts an armed run lets through to the limits check rather
#: than refusing. The connector reads PVAccess but does not yet write it, so a
#: raw put is the one PVAccess write route a readwrite run has; refusing it
#: would take PVAccess writes away from every deployment. It keeps the posture
#: it had before the raw-put block: the approval hook asks, and with limits
#: checking on each put is validated before it reaches the network. It moves to
#: :data:`_ARMED_BLOCKED` once the connector writes PVAccess.
#:
#: A pvaPy ``Channel`` is the exception inside the exception: it speaks Channel
#: Access as well, and only its PVAccess channels are answered here. See
#: :data:`_ARMED_CA_PROVIDER`.
_ARMED_CHECKED: dict[tuple[str, str], str] = {
    ("p4p.client.raw.Context", "put"): (
        "PVAccess channel write through the raw client; limits-checked, no connector route yet"
    ),
    ("p4p.client.thread.Context", "put"): (
        "PVAccess channel write through the thread client; limits-checked, no connector route yet"
    ),
    ("p4p.client.asyncio.Context", "put"): (
        "PVAccess channel write through the asyncio client; limits-checked, no connector route yet"
    ),
    ("p4p.client.cothread.Context", "put"): (
        "PVAccess channel write through the cothread client; limits-checked, no connector route yet"
    ),
    ("pvaccess.Channel", "put"): (
        "pvaPy write on a PVAccess channel, swept with its typed setters; limits-checked, "
        "no connector route yet"
    ),
    ("pvaccess.Channel", "putGet"): (
        "pvaPy write on a PVAccess channel, swept with its typed setters; limits-checked, "
        "no connector route yet"
    ),
    ("pvaccess.Channel", "asyncPut"): (
        "pvaPy write on a PVAccess channel, swept with its family; limits-checked, "
        "no connector route yet"
    ),
    ("pvaccess.Channel", "parsePut"): (
        "pvaPy JSON put; refused by the limits check, which has no value to bound"
    ),
    ("pvaccess.Channel", "parsePutGet"): (
        "pvaPy JSON put; refused by the limits check, which has no value to bound"
    ),
}

#: Classes of :data:`_ARMED_CHECKED` that also speak Channel Access, each with
#: its reason. pvaPy opens a ``Channel`` on PVAccess by default and on Channel
#: Access when it is handed ``pvaccess.CA`` — and a put on that channel is a raw
#: Channel Access write, the same one ``caput`` makes, which the connector does
#: carry. So an armed run answers the class's :data:`_ARMED_CHECKED` rows per
#: channel: a channel opened on PVAccess keeps the limits check, and every other
#: channel is refused like :data:`_ARMED_BLOCKED`. The binding gives a channel no
#: way to name its provider, so the armed block records it as the channel is
#: constructed; a channel it saw no provider for — built before the block was
#: armed, or by a route around the constructor — is refused, not trusted. The
#: constructor reading and the put sweep are pvaPy ``Channel``'s own, so the
#: table is that one class rather than a place to list others.
_ARMED_CA_PROVIDER: dict[str, str] = {
    "pvaccess.Channel": (
        "a pvaPy channel opened on pvaccess.CA is a raw Channel Access write; put through "
        "the connector"
    ),
}

#: Client entry points that are actions rather than channel writes, and keep
#: their own split in an armed run: an rpc payload, a Tango command or an OPC UA
#: method call has no channel address and no value a connector write could carry.
_ARMED_RPC: dict[tuple[str, str], str] = {
    ("p4p.client.raw.Context", "rpc"): "a PVAccess rpc: an arbitrary payload, not a channel write",
    (
        "p4p.client.thread.Context",
        "rpc",
    ): "a PVAccess rpc: an arbitrary payload, not a channel write",
    (
        "p4p.client.asyncio.Context",
        "rpc",
    ): "a PVAccess rpc: an arbitrary payload, not a channel write",
    (
        "p4p.client.cothread.Context",
        "rpc",
    ): "a PVAccess rpc: an arbitrary payload, not a channel write",
    (
        "tango.DeviceProxy",
        "command_inout",
    ): "a Tango command: an action on the device, not a channel write",
    (
        "tango.DeviceProxy",
        "command_inout_asynch",
    ): "a Tango command: an action on the device, not a channel write",
    (
        "tango.Connection",
        "command_inout",
    ): "the class that defines the Tango command every Connection subclass inherits",
    (
        "tango.Connection",
        "command_inout_asynch",
    ): "the class that defines the Tango command every Connection subclass inherits",
    ("tango.Group", "command_inout"): "a Tango command sent to every device the group matched",
    (
        "tango.Group",
        "command_inout_asynch",
    ): "a Tango command sent to every device the group matched",
    (
        "PyTango.DeviceProxy",
        "command_inout",
    ): "a Tango command, reached under the legacy PyTango name",
    ("pvaccess.RpcClient", "invoke"): "a pvaPy rpc: an arbitrary payload, not a channel write",
    (
        "asyncua.Node",
        "call_method",
    ): "an OPC UA method call: an action on the server, not a channel write",
    (
        "asyncua.client.ua_client.UaClient",
        "call",
    ): "the OPC UA Call service every asyncua method call funnels into",
    (
        "asyncua.client.ua_session.UaSession",
        "call",
    ): "the OPC UA Call service every asyncua method call funnels into",
    (
        "opcua.Node",
        "call_method",
    ): "an OPC UA method call through the legacy python-opcua package",
    (
        "opcua.client.ua_client.UaClient",
        "call",
    ): "the OPC UA Call service every python-opcua method call funnels into",
}

#: The OPC UA request funnels, each with its reason. Every service call goes out
#: through these, reads included, so they sit outside
#: :data:`_CLIENT_WRITE_TARGETS`: a readonly run refuses every row of that table,
#: and the connector reads through these in every mode. An armed run answers
#: each call by the request it carries: a request for a service in
#: :data:`_OPCUA_WRITE_REQUESTS` is refused like :data:`_ARMED_BLOCKED` unless
#: the write door is open, one in :data:`_OPCUA_CALL_REQUESTS` gets the answer
#: the ``call`` rows of :data:`_ARMED_RPC` give, and any other request passes.
#: A request the block cannot identify as one of the client's own request
#: classes, carrying a standard service id, is refused like a write.
_ARMED_BY_REQUEST: dict[tuple[str, str], str] = {
    (
        "asyncua.client.ua_session.UaSession",
        "_send_request",
    ): "the funnel every UaSession service call sends its request through",
    (
        "asyncua.client.ua_client.UaClient",
        "_send_request",
    ): "the funnel UaSession and the channel and session services send through",
    (
        "asyncua.client.ua_client.UASocketProtocol",
        "send_request",
    ): "the socket protocol's request call, which takes any request object",
    (
        "asyncua.client.ua_client.UASocketProtocol",
        "_send_request",
    ): "the socket protocol's serialising call, the last Python step before the socket",
    (
        "opcua.client.ua_client.UASocketClient",
        "send_request",
    ): "python-opcua's socket request call, which takes any request object",
    (
        "opcua.client.ua_client.UASocketClient",
        "_send_request",
    ): "python-opcua's serialising call, the last Python step before the socket",
}

#: OPC UA requests an armed run refuses through :data:`_ARMED_BY_REQUEST`, by
#: class name, each with the binary encoding id the specification gives it
#: (OPC UA Part 6), which is what the server reads off the wire. The services
#: match the write rows of :data:`_ARMED_BLOCKED`: attribute writes, history
#: updates and edits of the address space.
_OPCUA_WRITE_REQUESTS: dict[str, int] = {
    "WriteRequest": 673,
    "HistoryUpdateRequest": 700,
    "AddNodesRequest": 488,
    "AddReferencesRequest": 494,
    "DeleteNodesRequest": 500,
    "DeleteReferencesRequest": 506,
}

#: The OPC UA method-call request, answered like the ``call`` rows of
#: :data:`_ARMED_RPC`.
_OPCUA_CALL_REQUESTS: dict[str, int] = {"CallRequest": 712}

#: Client entry points an armed run lets through: they write no device, so the
#: connector has nothing to check on them.
_ARMED_PASSED: dict[tuple[str, str], str] = {
    ("p4p.server.raw.SharedPV", "post"): "server side: serves a PV, writes no device",
    ("p4p.server.raw.SharedPV", "open"): "server side: serves a PV, writes no device",
    ("p4p.server.thread.SharedPV", "post"): "server side: serves a PV, writes no device",
    ("p4p.server.thread.SharedPV", "open"): "server side: serves a PV, writes no device",
    ("p4p.server.asyncio.SharedPV", "post"): "server side: serves a PV, writes no device",
    ("p4p.server.asyncio.SharedPV", "open"): "server side: serves a PV, writes no device",
    ("tango.DeviceProxy", "put_property"): "writes the Tango database, not a device channel",
    ("pvaccess.PvaServer", "update"): "server side: serves a PV, writes no device",
    ("pvaccess.PvaServer", "updateUnchecked"): "server side: serves a PV, writes no device",
    ("pvaccess.PvaMirrorServer", "update"): "server side: serves a PV, writes no device",
    ("pvaccess.PvaMirrorServer", "updateUnchecked"): ("server side: serves a PV, writes no device"),
}

__all__ = [
    "CLIENT_PACKAGES",
    "_CLIENT_LIBRARY_NAMES",
    "_CLIENT_LIBRARY_SYMBOLS",
    "_CLIENT_LOADER_ROWS",
    "_CLIENT_WRITE_TARGETS",
    "_ARMED_BLOCKED",
    "_ARMED_BY_REQUEST",
    "_ARMED_CA_PROVIDER",
    "_ARMED_CHECKED",
    "_ARMED_PASSED",
    "_ARMED_RPC",
    "_ESCAPE_ROUTES",
    "_FRAMEWORK_WRITE_TARGETS",
    "_OPCUA_CALL_REQUESTS",
    "_OPCUA_WRITE_REQUESTS",
    "_READONLY_WRITE_TARGETS",
]
