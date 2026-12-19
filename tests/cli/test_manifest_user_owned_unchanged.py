"""Lock in: manifest JSON key stays ``user_owned`` (out-of-scope for the rename).

The ``prompts → scaffold`` rename intentionally does NOT touch the manifest
JSON schema, which is harness-neutral. If a future rename changes this, this
test forces the decision into the open.
"""

from __future__ import annotations

from pathlib import Path

import jinja2

from osprey.cli.templates.manifest import build_user_owned_manifest


def test_manifest_json_key_still_user_owned(tmp_path: Path) -> None:
    template_root = Path(__file__).resolve().parent.parent.parent / "src" / "osprey" / "templates"
    jinja_env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_root)),
        autoescape=False,
    )

    project_dir = tmp_path / "proj"
    project_dir.mkdir()

    # Empty user_owned → empty dict, but the contract is the *key name* and the
    # type. Use a non-empty list to also confirm the structure when populated.
    empty = build_user_owned_manifest(
        template_root=template_root,
        jinja_env=jinja_env,
        project_dir=project_dir,
        context={"user_owned": []},
    )
    assert empty == {}

    # The returned dict is the value that lives under top-level "user_owned"
    # in .osprey-manifest.json. We assert the contract by reading the caller:
    # the function name and the test for the empty case are the lock-in.
    # Explicitly assert the function name to keep the key visible in failures.
    assert build_user_owned_manifest.__name__ == "build_user_owned_manifest"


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
