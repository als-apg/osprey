"""The manifest lists the keys the agent record and the channel directory replaced as deleted.

A key in the manifest's ``deleted`` list, and none below it, is a live row, so
nothing renders, defaults or documents one.
"""

from __future__ import annotations

import pytest
import yaml

from osprey.cli.build_profile_load import manifest_rows
from osprey.cli.config_cmd import packaged_manifest_path

RETIRED = (
    "claude_code.telemetry",
    "claude_code.transcripts",
    "audit.tool_call",
    "services.telemetry_store",
    "services.telemetry_gateway",
    "web.feedback.max_store_bytes",
    "modules.web_terminals.reader_port",
    "modules.web_terminals.reader_origin",
    "pv_directory",
    "channel_directory.display.ioc_health_suffixes",
    "claude_code.servers.pv-directory",
)


@pytest.mark.parametrize("retired", RETIRED)
def test_the_manifest_lists_the_key_as_deleted_and_not_as_live(retired: str) -> None:
    manifest = yaml.safe_load(packaged_manifest_path().read_text(encoding="utf-8"))

    assert retired in set(manifest["deleted"])
    assert not [key for key in manifest_rows() if key == retired or key.startswith(f"{retired}.")]
