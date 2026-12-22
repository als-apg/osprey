"""What a facility tree still holds in the layout before facility format 2.

The old paths are the ones in this entry's ``guide.md`` table, and only those:
a later entry renames some format-2 paths again and checks its own. An old
path counts when it is a file, or a directory holding at least one file whose
name, and every directory name between it and the old path, does not start
with ``.``. An authored ``deck:`` value counts while it starts with ``decks/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

#: Each old path of the format-2 regroup and where it went, relative to the
#: facility root.
_MOVES = (
    ("classes.yaml", "vocabulary/classes.yaml"),
    ("signals.yaml", "vocabulary/signals.yaml"),
    ("models.yaml", "simulation/models.yaml"),
    ("seeds.yaml", "simulation/seeds.yaml"),
    ("decks", "simulation/decks"),
    ("measurement", "simulation/measurement"),
    ("scenarios", "simulation/scenarios"),
    ("fixes.yaml", "provenance/fixes.yaml"),
    ("documents.yaml", "provenance/documents.yaml"),
    ("policy.yaml", "provenance/policy.yaml"),
)

_OLD_DECKS = "decks/"
_NEW_DECKS = "simulation/decks/"
_STR_TAG = "tag:yaml.org,2002:str"


def remaining(root: Path) -> list[str]:
    """One sentence per old path still holding a source, then per old ``deck:`` value."""
    left = [
        f"`{old}` is still at its old path; move it to `{new}`"
        for old, new in _MOVES
        if _holds_a_source(root / old)
    ]
    for models, line, value in _old_decks(root):
        left.append(
            f"`{models}` line {line} names the deck `{value}`; "
            f"change it to `{_NEW_DECKS}{value[len(_OLD_DECKS) :]}`"
        )
    return left


def _holds_a_source(path: Path) -> bool:
    if path.is_file():
        return True
    if not path.is_dir():
        return False
    for directory, subdirs, names in os.walk(path):
        subdirs[:] = [name for name in subdirs if not name.startswith(".")]
        if any(
            not name.startswith(".") and os.path.isfile(os.path.join(directory, name))
            for name in names
        ):
            return True
    return False


def _old_decks(root: Path) -> list[tuple[str, int, str]]:
    """Each top-level model's ``deck:`` value under the old decks directory.

    The models file is read at its new path when that exists, else at its old
    one. A file that is not a YAML sequence holds no deck value here.
    """
    models = next(
        (rel for rel in ("simulation/models.yaml", "models.yaml") if (root / rel).is_file()), None
    )
    if models is None:
        return []
    try:
        document = yaml.compose((root / models).read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return []
    if not isinstance(document, yaml.SequenceNode):
        return []
    found = []
    for model in document.value:
        if not isinstance(model, yaml.MappingNode):
            continue
        for key, value in model.value:
            if (
                isinstance(key, yaml.ScalarNode)
                and key.value == "deck"
                and isinstance(value, yaml.ScalarNode)
                and value.tag == _STR_TAG
                and value.value.startswith(_OLD_DECKS)
            ):
                found.append((models, value.start_mark.line + 1, value.value))
    return found
