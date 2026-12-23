"""The agent-protection answers for ``config.yml``, pinned before any derivation.

``tests/fixtures/settings_registry/protected_answers.json`` records, for a fixed
corpus of key paths, whether :func:`osprey.cli.profile_conventions.is_protected_key_path`
called with ``"config.yml"`` answered *protected* on the tree where the record was
taken -- the hand-written ``PROTECTED_CONFIG_KEYS`` / ``PROTECTED_KEY_EXEMPTIONS``
table. The test below asks the live function the same questions and requires the
same answers, so a table computed from the settings registry has to reproduce the
hand-written one key for key.

Every corpus entry is a list of segments, never a dotted string: a segment may
contain a ``.`` (a server named ``demo.v2``), and re-splitting it would ask a
different question.

The corpus (built by :func:`build_corpus`) covers:

* every key of the packaged ``config_key_manifest.yml``, with each placeholder
  (``<app>``, ``<server>``, ...) instantiated twice -- once with a plain name and
  once with one segment that contains a dot;
* every ancestor block of each of those keys;
* an unknown child under every key and every block;
* every ``config.yml`` pattern of today's table, instantiated the same way (each
  ``*`` segment filled with both names), with its ancestors, the pattern root
  itself and a child and grandchild below it;
* every exemption, its parent, a child below it, and sibling keys beside it.

The record is generated once and committed. Regenerating it is how the baseline
was *taken*, never how a mismatch is fixed: when the live answers drift, the
derivation's data is wrong, not the record. The generator is this module run as
a script, from the repository root, on the tree the record pins::

    python tests/settings_registry/test_protected_record.py --write
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from osprey.cli.profile_conventions import (
    PROTECTED_CONFIG_KEYS,
    PROTECTED_KEY_EXEMPTIONS,
    is_protected_key_path,
)

TARGET_FILE = "config.yml"

_REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = _REPO_ROOT / "tests" / "fixtures" / "settings_registry" / "protected_answers.json"
MANIFEST_PATH = _REPO_ROOT / "src" / "osprey" / "profiles" / "config_key_manifest.yml"

#: The two names every placeholder and every ``*`` segment is instantiated with:
#: a plain one, and one whose single segment contains a dot.
PLAIN_NAME = "demo"
DOTTED_NAME = "demo.v2"
INSTANCE_NAMES = (PLAIN_NAME, DOTTED_NAME)

#: The segment used for "a key nobody declared" below a key or block.
UNKNOWN_CHILD = "zz_unknown_child"

_PLACEHOLDER = re.compile(r"^<[^<>]+>$")

Path_ = tuple[str, ...]


def _instantiate(segments: Path_, is_slot) -> Iterator[Path_]:
    """Yield ``segments`` once per instance name, every slot filled with that name."""
    if not any(is_slot(segment) for segment in segments):
        yield segments
        return
    for name in INSTANCE_NAMES:
        yield tuple(name if is_slot(segment) else segment for segment in segments)


def _with_ancestors(path: Path_) -> Iterator[Path_]:
    for end in range(1, len(path) + 1):
        yield path[:end]


def _manifest_paths() -> Iterator[Path_]:
    import yaml

    document = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    for dotted in document["keys"]:
        segments = tuple(dotted.split("."))
        for instance in _instantiate(segments, lambda s: bool(_PLACEHOLDER.match(s))):
            for path in _with_ancestors(instance):
                yield path
                yield (*path, UNKNOWN_CHILD)


def _pattern_paths() -> Iterator[Path_]:
    for pattern in PROTECTED_CONFIG_KEYS[TARGET_FILE]:
        parts = tuple(pattern.split("."))
        wildcard_tail = parts[-1] == "*"
        if wildcard_tail:
            parts = parts[:-1]
        for instance in _instantiate(parts, lambda s: s == "*"):
            yield from _with_ancestors(instance)
            yield (*instance, UNKNOWN_CHILD)
            yield (*instance, UNKNOWN_CHILD, UNKNOWN_CHILD)
            for name in INSTANCE_NAMES:
                yield (*instance, name)
            # A sibling of the pattern's last segment under the same parent.
            yield (*instance[:-1], f"{instance[-1]}_sibling")


def _exemption_paths() -> Iterator[Path_]:
    for exemption in PROTECTED_KEY_EXEMPTIONS.get(TARGET_FILE, frozenset()):
        yield from _with_ancestors(exemption)
        yield (*exemption, UNKNOWN_CHILD)
        yield (*exemption, UNKNOWN_CHILD, UNKNOWN_CHILD)
        parent, leaf = exemption[:-1], exemption[-1]
        yield (*parent, f"{leaf}_sibling")
        yield (*parent, f"{leaf}s")
        yield (*parent, leaf[:-1])
        yield (*parent, UNKNOWN_CHILD)
        # The same leaf under a different parent.
        yield (UNKNOWN_CHILD, leaf)


def build_corpus() -> list[Path_]:
    """Every key path the record answers, deduplicated and sorted."""
    paths: set[Path_] = set()
    for source in (_manifest_paths(), _pattern_paths(), _exemption_paths()):
        paths.update(source)
    return sorted(paths)


def answer(paths: Iterable[Path_]) -> list[dict]:
    return [
        {"path": list(path), "protected": is_protected_key_path(TARGET_FILE, path)}
        for path in paths
    ]


def write_record() -> None:
    # One answer per line, so a later diff of the record reads key by key.
    lines = [json.dumps(entry) for entry in answer(build_corpus())]
    body = ",\n  ".join(lines)
    text = (
        "{\n"
        f' "target_file": {json.dumps(TARGET_FILE)},\n'
        ' "generator": "python tests/settings_registry/test_protected_record.py --write",\n'
        f' "answers": [\n  {body}\n ]\n'
        "}\n"
    )
    json.loads(text)
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(text, encoding="utf-8")


def _load_record() -> dict:
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def test_record_targets_config_yml() -> None:
    record = _load_record()
    assert record["target_file"] == TARGET_FILE
    paths = [entry["path"] for entry in record["answers"]]
    assert paths, "the pinned record is empty"
    assert all(isinstance(p, list) and p and all(isinstance(s, str) for s in p) for p in paths)
    assert len({tuple(p) for p in paths}) == len(paths), "duplicate corpus entries"
    # Both answers occur, and the exemptions are pinned as unprotected.
    answers = {tuple(e["path"]): e["protected"] for e in record["answers"]}
    assert set(answers.values()) == {True, False}
    assert answers[("hooks", "debug")] is False
    assert answers[("web_terminal", "port")] is False
    assert answers[("hooks",)] is True
    # A placeholder segment that contains a dot is asked as one segment.
    assert any(DOTTED_NAME in path for path in answers)


def test_live_answers_match_the_pinned_record() -> None:
    record = _load_record()
    mismatches = [
        (entry["path"], entry["protected"])
        for entry in record["answers"]
        if is_protected_key_path(TARGET_FILE, tuple(entry["path"])) != entry["protected"]
    ]
    assert not mismatches, (
        f"{len(mismatches)} key path(s) answer differently from the pinned record "
        f"(path, recorded answer); fix the derivation's data, never the record: "
        f"{mismatches[:20]}"
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/settings_registry/test_protected_record.py --write")
    write_record()
    print(f"wrote {RECORD_PATH.relative_to(_REPO_ROOT)}")
