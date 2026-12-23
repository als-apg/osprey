"""Registering the built-in connectors loads no dataframe stack.

A connector-host child and every server register the built-ins before they
serve anything, the archivers included. pandas is the archivers' answer format,
so nothing needs it, or pyarrow and numexpr behind it, until a query returns.
"""

from __future__ import annotations

import subprocess
import sys


def test_registering_the_builtin_connectors_imports_no_dataframe_stack():
    code = (
        "import sys\n"
        "from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors\n"
        "register_builtin_connectors()\n"
        "assert 'mock_archiver' in ConnectorFactory._archiver_connectors\n"
        "loaded = sorted({'pandas', 'pyarrow', 'numexpr'} & set(sys.modules))\n"
        "assert not loaded, f'registering the built-in connectors imported: {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_an_archiver_module_imports_without_pandas():
    """Each archiver module, imported on its own, leaves pandas for the query."""
    code = (
        "import importlib, sys\n"
        "for name in ('_base', '_timerange', '_mock_archiver_connector',\n"
        "             '_epics_archiver_connector', '_mongodb_archiver_connector',\n"
        "             '_doocs_archiver_connector', '_mya_archiver_connector',\n"
        "             '_no_archiver_connector'):\n"
        "    importlib.import_module(f'osprey_connectors.archiver.{name}')\n"
        "    assert 'pandas' not in sys.modules, f'{name} imported pandas'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
