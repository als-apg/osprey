"""A person's rendered context may not pin its own Claude Code version.

A person's image is built FROM the deployment's image, which installs the one
Claude Code every login runs. Beside the refusal of a person file that pins
``claude_code.cli_version``, the build refuses a person's rendered context whose
pin differs from the deployment's.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.cli import build_cmd
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.workspace import BUILD_DIR_NAME


def _context(root: Path, pin: str | None) -> Path:
    (root / BUILD_DIR_NAME).mkdir(parents=True)
    config = yaml.safe_dump({"claude_code": {"cli_version": pin}} if pin else {})
    (root / BUILD_DIR_NAME / "config.yml").write_text(config, encoding="utf-8")
    return root


def test_a_person_context_with_another_cli_pin_than_the_deployment_is_refused(
    tmp_path: Path,
) -> None:
    deployment = _context(tmp_path / "pl", "2.1.146")
    alice = _context(tmp_path / "pl-alice", "2.1.147")

    with pytest.raises(BuildProfileError, match="pl-alice.*claude_code.cli_version"):
        build_cmd._refuse_own_cli_pin(deployment, alice)


def test_a_person_context_with_the_deployments_cli_pin_is_accepted(tmp_path: Path) -> None:
    deployment = _context(tmp_path / "pl", "2.1.146")
    alice = _context(tmp_path / "pl-alice", "2.1.146")

    build_cmd._refuse_own_cli_pin(deployment, alice)
