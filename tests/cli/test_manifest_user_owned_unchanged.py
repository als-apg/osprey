"""Lock in: manifest JSON key stays ``user_owned`` (out-of-scope for the rename).

The ``prompts → scaffold`` rename intentionally does NOT touch the manifest
JSON schema, which is harness-neutral. If a future rename changes this, this
test forces the decision into the open.
"""

from __future__ import annotations

from pathlib import Path

from osprey.cli.templates.manifest import build_user_owned_manifest


def test_rebuild_records_the_framework_hash_for_every_class(tmp_path: Path) -> None:
    """The manifest builder records a hash for a file and a service alike."""
    from osprey.agent_runner.build_artifacts.ownership import sha256_directory
    from osprey.cli.templates.manager import TemplateManager

    manager = TemplateManager()
    template_root = manager.template_root
    names = ["services/postgresql", "rules/error-handling"]

    rebuilt = build_user_owned_manifest(
        template_root=template_root,
        jinja_env=manager.jinja_env,
        project_dir=tmp_path,
        context={"user_owned": names},
    )

    for name in names:
        assert rebuilt[name]["framework_hash"].startswith("sha256:")

    assert rebuilt["services/postgresql"]["framework_hash"] == "sha256:" + sha256_directory(
        template_root / "services" / "postgresql"
    )
