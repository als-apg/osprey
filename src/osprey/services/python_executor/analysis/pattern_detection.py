"""
Pattern detection for control system operations in generated code.

This module provides framework-standard pattern detection for identifying control
system operations (reads/writes) in generated Python code. The framework provides
unified patterns that work across all control systems. Users can optionally override
these patterns in their config.yml for custom workflows.

Key Design Principle:
    Patterns are control-system-agnostic because all modern code uses the
    osprey.runtime unified API (read_channel/write_channel). The control_system.type
    config only affects which connector is used at runtime, not which patterns
    are used for approval detection.

Related to Issue #18 - Control System Abstraction (Layer 1)
"""

import re
from typing import Any

from osprey_connectors.logger import get_logger

logger = get_logger("pattern_detection")


def get_framework_standard_patterns() -> dict[str, list[str]]:
    """
    Get framework-standard patterns for detecting control system operations.

    PURPOSE: These patterns detect the *standard spellings* of control system
    interaction — the unified API and direct library calls that would bypass the
    connector's safety features (limits checking, verification, approval). They
    are an intent classifier feeding the approval flow and the audit trail, not
    an enforcement boundary: a trivially aliased call (``from epics import caput
    as _w``) evades any call-site regex. Readonly runs are *enforced* at runtime
    instead — by the wrapper's readonly guard, the connector base class's
    ``OSPREY_EXECUTION_MODE`` refusal, and the EPICS connector's read_only
    gateway selection — and readwrite runs always require human approval.

    Pattern Categories:
    1. **Approved API**: osprey.runtime unified API with full safety features
    2. **Circumvention Detection**: Direct control system library calls that bypass safety
    3. **Future-Proofing**: Patterns for other control systems (Tango, LabVIEW, etc.)

    The framework provides these as sensible defaults. Users can override or extend
    them in config.yml under control_system.patterns if needed for custom workflows.

    Returns:
        Dictionary with 'write' and 'read' pattern lists

    Security Note:
        This is best-effort TEXT MATCHING, not a list of what OSPREY can
        enforce. It names the spellings the framework happens to know -
        osprey.runtime, Channel Access clients (aioca's and pyepics'
        ``caput``, pyepics' ``PV``), p4p (PVAccess), pvaPy
        (``pvaccess``, Channel Access and PVAccess), PyTango, doocs4py,
        asyncua and python-opcua (OPC UA) and LabVIEW bindings - and a library or an idiom outside that
        list is simply not detected. Extend it with facility-specific
        spellings under control_system.patterns in config.yml. The layers that
        do NOT depend on spelling are the ones to rely on: the readonly
        runtime guard, the readonly import denylist
        (``check_readonly_imports``), and the always-ask approval policy for
        readwrite runs.
    """
    return {
        "write": [
            # ============================================================
            # APPROVED: osprey.runtime unified API (has all safety features)
            # ============================================================
            r"\bwrite_channel\s*\(",  # write_channel('PV', value)
            r"\bwrite_channels\s*\(",  # write_channels({'PV1': val1, ...})
            # ============================================================
            # CIRCUMVENTION DETECTION: EPICS Channel Access (aioca, pyepics)
            # ============================================================
            r"\bcaput\s*\(",  # caput('PV', value) - standalone
            r"epics\.caput\(",  # epics.caput('PV', value)
            r"\.put\s*\(",  # pv.put(value) - PV object method
            r"\.set_value\s*\(",  # pv.set_value(value)
            r"PV\([^)]*\)\.put",  # PV('PV').put(value)
            r"epics\.PV\([^)]*\)\.put",  # epics.PV('PV').put(value)
            # ============================================================
            # CIRCUMVENTION DETECTION: PVAccess (p4p library)
            # ============================================================
            # Anchored to p4p on purpose. A bare r"\.post\s*\(" would flag every
            # requests.post() in ordinary analysis code, so put/post count as a
            # control system write only when p4p is named somewhere in the code
            # - which covers the thread, asyncio and cothread client modules and
            # any alias or wrapper spelling built on top of them.
            r"\bp4p\b[\s\S]*?\.put\s*\(",  # p4p.client.{thread,asyncio,cothread} put
            r"\bp4p\b[\s\S]*?\.post\s*\(",  # p4p.server SharedPV.post(value)
            r"\.rpc\s*\(",  # ctxt.rpc(request) - a PVA RPC call can write
            r"\bSharedPV\b",  # serving a PV puts values on the wire
            # ============================================================
            # CIRCUMVENTION DETECTION: PVAccess / Channel Access (pvaPy library)
            # ============================================================
            # The generic r"\.put\s*\(" above catches a plain Channel.put()
            # only; pvaPy also spells one typed setter per scalar kind
            # (putDouble, putScalarArray, ...), putGet, asyncPut,  # noqa: ERA001 -- a list of method names
            # parsePut/parsePutGet and MultiChannel.putAsDoubleArray. These are
            # NOT anchored to pvaccess, as RpcClient below is not: an import
            # built at runtime - importlib.import_module("pva" + "ccess") -
            # never writes that token. The setters are named rather than
            # matched as any camelCase put, which would also flag OpenCV's
            # putText; the runtime guards sweep the whole family whatever the
            # regex sees.
            r"\.put(?:Get|Boolean|Byte|Double|Float|Int|Long|Short|String|ScalarArray"  # ch.putDouble(1.0)
            r"|UByte|UInt|ULong|UShort|AsDoubleArray)\w*\s*\(",  # mc.putAsDoubleArray(...)
            r"\.asyncPut\s*\(",  # ch.asyncPut(pv, cb, err)
            r"\.parsePut\w*\s*\(",  # ch.parsePut([...]), ch.parsePutGet([...])
            r"\bRpcClient\s*\(",  # pvaccess.RpcClient('SVC') - a PVA RPC call can write
            r"\bpvaccess\b[\s\S]*?\.invoke\s*\(",  # RpcClient(...).invoke(request)
            r"\b(?:PvaServer|PvaMirrorServer|RpcServer|CaIoc)\b",  # serving PVs, like SharedPV
            # ============================================================
            # CIRCUMVENTION DETECTION: Tango (PyTango library)
            # ============================================================
            r"DeviceProxy\([^)]*\)\.write_attribute\(",  # DeviceProxy(...).write_attribute(...)
            r"\.write_attribute\s*\(",  # device.write_attribute(...)
            r"\.write_attribute_asynch\s*\(",  # device.write_attribute_asynch(...)
            r"tango\.DeviceProxy\([^)]*\)\.write",  # tango.DeviceProxy(...).write_attribute(...)
            # ============================================================
            # CIRCUMVENTION DETECTION: DOOCS (doocs4py library)
            # ============================================================
            # Anchored to doocs4py for the same reason the p4p entries are
            # anchored: a bare r"\.set\s*\(" would flag every set() call in
            # ordinary analysis code.
            r"\bdoocs4py\b[\s\S]*?\.set\s*\(",  # doocs4py.set('ADDRESS', value)
            # ============================================================
            # CIRCUMVENTION DETECTION: OPC UA (asyncua, python-opcua)
            # ============================================================
            # Node.write_attribute is matched by the Tango entry above and
            # python-opcua's Node.set_value by the EPICS one.
            r"\.write_values?\s*\(",  # node.write_value(v), client.write_values(nodes, vals)
            r"\.write_attributes\s*\(",  # client.uaclient.write_attributes(nodeids, dvs)
            r"\.write_params\s*\(",  # node.write_params(params)
            r"\.call_method\s*\(",  # node.call_method(method, *args) - an OPC UA method call
            # A request built by hand and sent below the service methods.
            r"\._?send_request\s*\(",  # uaclient.protocol.send_request(request), session._send_request
            r"\b(?:Write|Call|HistoryUpdate|AddNodes|AddReferences|DeleteNodes|DeleteReferences)Request\s*\(",  # ua.WriteRequest(...)
            # ============================================================
            # CIRCUMVENTION DETECTION: LabVIEW (potential patterns)
            # ============================================================
            # Note: LabVIEW Python integration varies by implementation
            # Add patterns as needed based on your LabVIEW integration
            r"labview\.set_control\(",  # Example LabVIEW pattern
            r"\.SetControlValue\(",  # Example LabVIEW ActiveX pattern
            # ============================================================
            # ADVANCED: Direct connector usage (internal/advanced use)
            # ============================================================
            r"connector\.write_channel\(",  # Direct connector access
        ],
        "read": [
            # ============================================================
            # APPROVED: osprey.runtime unified API (has all safety features)
            # ============================================================
            r"\bread_channel\s*\(",  # read_channel('PV')
            # ============================================================
            # CIRCUMVENTION DETECTION: EPICS Channel Access (aioca, pyepics)
            # ============================================================
            r"\bcaget\s*\(",  # caget('PV') - standalone
            r"epics\.caget\(",  # epics.caget('PV')
            r"\.get\s*\(",  # pv.get() - PV object method
            r"\.get_value\s*\(",  # pv.get_value()
            r"PV\([^)]*\)\.get",  # PV('PV').get()
            r"epics\.PV\([^)]*\)\.get",  # epics.PV('PV').get()
            # ============================================================
            # CIRCUMVENTION DETECTION: PVAccess (p4p library)
            # ============================================================
            # The generic r"\.get\s*\(" above already matches ctxt.get(); the
            # p4p-anchored spellings name the library in detected_patterns so the
            # audit trail records where the operation came from, and they add
            # monitor(), which nothing else covers.
            r"\bp4p\b[\s\S]*?\.get\s*\(",  # p4p.client.thread Context.get('PV')
            r"\bp4p\b[\s\S]*?\.monitor\s*\(",  # p4p Context.monitor('PV', cb)
            r"\bContext\s*\(",  # Context('pva') - p4p client context creation
            # ============================================================
            # CIRCUMVENTION DETECTION: PVAccess / Channel Access (pvaPy library)
            # ============================================================
            # Anchored to pvaccess. The generic r"\.get\s*\(" already matches
            # Channel.get(); these name the library in detected_patterns, as
            # the p4p entries do, and add the reads nothing else covers - the
            # monitor family (monitor, subscribe, startMonitor, qMonitor, ...),
            # asyncGet/getPut/getAsDoubleArray, and Channel/MultiChannel
            # creation, which opens a connection but puts nothing on the wire.
            r"\bpvaccess\b[\s\S]*?\.(?:get|asyncGet|getPut|getAsDoubleArray)\s*\(",
            r"\bpvaccess\b[\s\S]*?\.(?:monitor|monitorAsDoubleArray|qMonitor|subscribe|startMonitor)\s*\(",
            r"\bpvaccess\b[\s\S]*?\b(?:Multi)?Channel\s*\(",  # Channel('PV', pvaccess.CA)
            # ============================================================
            # CIRCUMVENTION DETECTION: Tango (PyTango library)
            # ============================================================
            r"DeviceProxy\([^)]*\)\.read_attribute\(",  # DeviceProxy(...).read_attribute(...)
            r"\.read_attribute\s*\(",  # device.read_attribute(...)
            r"\.read_attribute_asynch\s*\(",  # device.read_attribute_asynch(...)
            r"tango\.DeviceProxy\([^)]*\)\.read",  # tango.DeviceProxy(...).read_attribute(...)
            # ============================================================
            # CIRCUMVENTION DETECTION: OPC UA (asyncua, python-opcua)
            # ============================================================
            r"\.read_(?:data_)?values?\s*\(",  # node.read_value(), client.read_values(nodes)
            r"\.subscribe_data_change\s*\(",  # sub.subscribe_data_change(node)
            # ============================================================
            # CIRCUMVENTION DETECTION: LabVIEW (potential patterns)
            # ============================================================
            r"labview\.get_control\(",  # Example LabVIEW pattern
            r"\.GetControlValue\(",  # Example LabVIEW ActiveX pattern
            # ============================================================
            # ADVANCED: Direct connector usage (internal/advanced use)
            # ============================================================
            r"connector\.read_channel\(",  # Direct connector access
        ],
    }


def _merge_patterns(
    framework: dict[str, list[str]], custom: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Merge custom patterns with framework standards (deduplicating)."""
    write = framework["write"] + [p for p in custom.get("write", []) if p not in framework["write"]]
    read = framework["read"] + [p for p in custom.get("read", []) if p not in framework["read"]]
    return {"write": write, "read": read}


def detect_control_system_operations(
    code: str,
    patterns: dict[str, list[str]] | None = None,
    control_system_type: str | None = None,
    pattern_mode: str | None = None,
) -> dict[str, Any]:
    """
    Detect control system operations using framework-standard or custom patterns.

    This function analyzes Python code to detect read and write operations.
    By default, it uses framework-standard control-system-agnostic patterns.
    Users can optionally provide custom patterns via config or parameters.

    Args:
        code: Python code string to analyze
        patterns: Optional pattern dictionary with structure:
                 {'write': [patterns...], 'read': [patterns...]}
                 If None, will try to load from config, then fall back to framework standards
        control_system_type: Control system type (for logging/metadata only).
                            If None, will attempt to load from config
                            Note: This does NOT affect which patterns are used!
        pattern_mode: How custom patterns combine with framework standards.
                     "extend" (default) — custom patterns are appended to framework standards
                     "override" — custom patterns completely replace framework standards

    Returns:
        Dict with operation detection results:
        {
            'has_writes': bool,
            'has_reads': bool,
            'control_system_type': str,  # For logging/metadata
            'detected_patterns': {
                'writes': List[str],  # Matched pattern regexes
                'reads': List[str]    # Matched pattern regexes
            }
        }

    Examples:
        Approved unified API (recommended):
        >>> code = "write_channel('BEAM:CURRENT', 500.0)"
        >>> result = detect_control_system_operations(code)
        >>> result['has_writes']
        True

        EPICS circumvention detected (standard spelling of a direct library call):
        >>> code = "epics.caput('BEAM:CURRENT', 500.0)"
        >>> result = detect_control_system_operations(code)
        >>> result['has_writes']
        True

        >>> code = "value = read_channel('BEAM:CURRENT')"
        >>> result = detect_control_system_operations(code)
        >>> result['has_reads']
        True
    """
    # Load control_system_type for logging/metadata (doesn't affect patterns!)
    if control_system_type is None:
        try:
            from osprey_connectors.config import get_config_value

            configured_type = get_config_value("control_system.type", "unknown")
            control_system_type = configured_type if isinstance(configured_type, str) else "unknown"
        except Exception:
            control_system_type = "unknown"

    # Resolve pattern_mode: default to "extend" (safe)
    if pattern_mode is None:
        pattern_mode = "extend"

    # Get patterns: extend or override framework standards
    framework = get_framework_standard_patterns()

    if patterns is not None:
        # Patterns passed directly (e.g., from approval hook)
        if pattern_mode == "override":
            logger.info("Using override patterns (framework standards replaced)")
        else:
            patterns = _merge_patterns(framework, patterns)
    else:
        try:
            from osprey_connectors.config import get_config_value

            custom_patterns = get_config_value("control_system.patterns", None)

            if (
                custom_patterns is not None
                and isinstance(custom_patterns, dict)
                and ("write" in custom_patterns or "read" in custom_patterns)
            ):
                # Read mode from config if not explicitly passed
                if pattern_mode == "extend":
                    config_mode = custom_patterns.get("mode", "extend")
                    if config_mode == "override":
                        pattern_mode = "override"

                if pattern_mode == "override":
                    patterns = {
                        "write": custom_patterns.get("write", []),
                        "read": custom_patterns.get("read", []),
                    }
                    logger.info(
                        "Using override patterns from config.yml (framework standards replaced)"
                    )
                else:
                    patterns = _merge_patterns(framework, custom_patterns)
                    logger.info("Merged custom patterns from config.yml with framework standards")
            else:
                patterns = framework

        except Exception as e:
            logger.debug(
                f"Could not load patterns from config: {e}. Using framework standard patterns."
            )
            patterns = framework

    # Extract write and read patterns
    write_patterns = patterns.get("write", [])
    read_patterns = patterns.get("read", [])

    # Track which patterns matched
    detected_writes = []
    detected_reads = []

    # Check for writes
    for pattern in write_patterns:
        try:
            if re.search(pattern, code):
                detected_writes.append(pattern)
        except re.error as e:
            logger.warning(f"Invalid regex pattern '{pattern}': {e}")

    # Check for reads
    for pattern in read_patterns:
        try:
            if re.search(pattern, code):
                detected_reads.append(pattern)
        except re.error as e:
            logger.warning(f"Invalid regex pattern '{pattern}': {e}")

    has_writes = len(detected_writes) > 0
    has_reads = len(detected_reads) > 0

    result = {
        "has_writes": has_writes,
        "has_reads": has_reads,
        "control_system_type": control_system_type,
        "detected_patterns": {"writes": detected_writes, "reads": detected_reads},
    }

    if has_writes or has_reads:
        logger.debug(
            f"Detected control system operations: "
            f"writes={has_writes}, reads={has_reads}, "
            f"type={control_system_type}"
        )

    return result
