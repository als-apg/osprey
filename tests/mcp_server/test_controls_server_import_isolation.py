"""What the controls server loads before it answers its first request.

Every agent session starts one controls server, so what its modules import at
module scope is paid once per session, before ``initialize`` is answered.
"""

import subprocess
import sys


def test_the_controls_server_starts_without_the_dataframe_stack():
    """The server, its context and its tools import with no pandas loaded.

    Only ``archiver_read`` works on dataframes, and only once a query returns.
    """
    code = (
        "import sys;"
        "import osprey.mcp_server.control_system.server;"
        "import osprey.mcp_server.control_system.server_context;"
        "from osprey_connectors.factory import register_builtin_connectors;"
        "register_builtin_connectors();"
        "from osprey.mcp_server.control_system.tools import ("
        "    archiver_read, channel_limits, channel_read, channel_write, control_target);"
        "bad = sorted({'pandas', 'pyarrow', 'numexpr'} & set(sys.modules));"
        "assert not bad, f'the controls server imported: {bad}';"
        "print('CLEAN')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "CLEAN" in result.stdout
