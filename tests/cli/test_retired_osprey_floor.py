"""``requires_osprey_version`` is no profile key.

A profile states no OSPREY version; CI installs the release the deployment
stamp records. A file that still spells the key is refused as spelling an
unknown key. The upgrade deletes it, see
:mod:`tests.upgrade.test_retire_requires_osprey_version_step`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile_load import load_profile_document
from osprey_connectors.errors import BuildProfileError
from tests.upgrade.entry_steps import write_file


@pytest.mark.parametrize("rel", ["profile.yml", "tiers/readonly.yml"])
def test_a_file_spelling_the_key_is_refused_as_an_unknown_key(tmp_path: Path, rel: str) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n")
    path = write_file(tmp_path, rel, "name: demo\nrequires_osprey_version: '>=2026.10.0'\n")

    with pytest.raises(BuildProfileError, match=r"Unknown .*requires_osprey_version"):
        load_profile_document(path)
