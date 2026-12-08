"""The scope of every manifest key, pinned so each change to it is a reviewed diff.

``tests/fixtures/settings_registry/scope_answers.json`` records, for every key of
the packaged ``config_key_manifest.yml`` in manifest order, the scope the settings
registry answered for it (the scope of the family that claims the key) on the
tree where the record was taken. The test below asks the live registry the same
question and requires the same answers, so a registry change that moves a key
from one scope to another shows up as an edit of this record -- visible in review
and in the changelog -- and never slips in through a family glob.

Keys are recorded as the manifest spells them (dotted, placeholders such as
``<app>`` kept verbatim): that spelling is how the registry indexes its keys, so
the record asks exactly the question :meth:`SettingsRegistry.family_of` answers.

The record is generated once and committed. Regenerating it is how the baseline
was *taken*, never how a mismatch is fixed: when a live answer drifts without a
deliberate scope change, the registry's data is wrong, not the record. A
deliberate scope change edits the record by hand, entry by entry. The generator
is this module run as a script, from the repository root, on the tree the record
pins::

    python tests/settings_registry/test_scope_record.py --write
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from osprey.settings_registry import Scope, registry

_REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = _REPO_ROOT / "tests" / "fixtures" / "settings_registry" / "scope_answers.json"

GENERATOR = "python tests/settings_registry/test_scope_record.py --write"


def live_answers() -> list[dict]:
    """One ``{"key", "scope"}`` answer per manifest key, in manifest order."""
    reg = registry()
    return [{"key": key, "scope": str(reg.family_of(key).scope)} for key in reg.keys]


def write_record() -> None:
    # One answer per line, so a later diff of the record reads key by key.
    lines = [json.dumps(entry) for entry in live_answers()]
    body = ",\n  ".join(lines)
    text = f'{{\n "generator": {json.dumps(GENERATOR)},\n "answers": [\n  {body}\n ]\n}}\n'
    json.loads(text)
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(text, encoding="utf-8")


def _load_record() -> dict:
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def test_record_is_well_formed() -> None:
    record = _load_record()
    assert record["generator"] == GENERATOR
    answers = record["answers"]
    assert answers, "the pinned record is empty"
    keys = [entry["key"] for entry in answers]
    assert all(isinstance(k, str) and k for k in keys)
    assert len(set(keys)) == len(keys), "duplicate keys in the record"
    valid = {scope.value for scope in Scope}
    assert {entry["scope"] for entry in answers} <= valid
    # The record carries real answers, not one scope for everything.
    assert {"deployment", "tier"} <= {entry["scope"] for entry in answers}


def test_record_covers_exactly_the_manifest_keys_in_order() -> None:
    recorded = [entry["key"] for entry in _load_record()["answers"]]
    live = list(registry().keys)
    missing = [k for k in live if k not in set(recorded)]
    extra = [k for k in recorded if k not in set(live)]
    assert not missing and not extra, (
        f"the record and the manifest disagree on the key set; "
        f"missing from the record: {missing[:20]}; not in the manifest: {extra[:20]}"
    )
    assert recorded == live, "the record's keys are not in manifest order"


def test_live_scopes_match_the_pinned_record() -> None:
    reg = registry()
    mismatches = [
        (entry["key"], entry["scope"], str(reg.family_of(entry["key"]).scope))
        for entry in _load_record()["answers"]
        if entry["key"] in reg.keys and str(reg.family_of(entry["key"]).scope) != entry["scope"]
    ]
    assert not mismatches, (
        f"{len(mismatches)} key(s) answer a different scope from the pinned record "
        f"(key, recorded, live); a deliberate scope change edits the record entry by "
        f"entry, anything else is a registry bug: {mismatches[:20]}"
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit(f"usage: {GENERATOR}")
    write_record()
    print(f"wrote {RECORD_PATH.relative_to(_REPO_ROOT)}")
