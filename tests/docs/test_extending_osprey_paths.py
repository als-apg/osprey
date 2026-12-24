"""Every in-repo pointer on ``contributing/extending-osprey`` must still resolve.

That page is the developer entry point: it is almost entirely pointers — "the
connector base class lives in ``src/osprey/connectors/base.py``", "the
shipped entrypoint is ``osprey.services.virtual_accelerator.entrypoint``". Pointers
of that shape are exactly the prose that rots silently. Sphinx renders a stale
one as a perfectly formatted inline literal, no warning, and a developer loses
an afternoon before concluding the docs are wrong.

So this gate reads the page's inline literals and resolves them for real:

* a literal that looks like a repo path (``src/…``, ``packages/…``,
  ``tests/…``, ``plugins/…``) must exist on disk, relative to the repo root;
* a literal that looks like a dotted Python name under ``lume`` or ``osprey``
  must actually import — the module prefix via :func:`importlib.import_module`,
  the final segment via :func:`getattr`.

Two platform notes. The virtual-accelerator wheels (``lume_pva_apg``,
``pcaspy``) are published for linux-x86_64 only, so on a developer's Mac the
import half of a pointer to that stack cannot be resolved at all. A missing
one of those is reported as a skip with the reason spelled out, never as a
pass and never as a failure; any *other* :class:`ModuleNotFoundError` is a
genuine stale pointer and fails.
"""

from __future__ import annotations

import importlib
import keyword
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: The page under guard, relative to the repo root.
_PAGE = Path("docs") / "source" / "contributing" / "extending-osprey.rst"

#: RST inline literal: ``…``. Backticks and newlines cannot appear inside one,
#: which is what keeps this from swallowing a whole paragraph between two
#: unrelated literals.
_LITERAL_PATTERN = re.compile(r"``([^`\n]+)``")

#: A literal is treated as a repo path when it starts with one of these. The
#: page also cites ``docs/…`` paths, but those move around constantly during a
#: restructure and are covered by the Sphinx build itself; the four trees
#: below are the ones a developer is being sent to read. ``plugins/`` holds
#: the shipped skills.
_PATH_PREFIXES = ("src/", "packages/", "tests/", "plugins/")

#: Shell-glob metacharacters. A literal carrying one is a pattern, not a path,
#: and is satisfied by any single match.
_GLOB_CHARS = "*?["

#: ``src/osprey/foo.py:217`` — the house style for citing a specific line. The
#: line number is not part of the path.
_LINE_SUFFIX = re.compile(r":\d+(?:-\d+)?$")

#: Top-level modules installed only on linux-x86_64 (pyproject's
#: ``virtual-accelerator`` extra marks the ``lume-pva-apg`` entry
#: ``sys_platform == 'linux' and platform_machine == 'x86_64'``, and pcaspy
#: rides it). Absent here means "wrong platform", not
#: "stale pointer".
_PLATFORM_GATED_MODULES = frozenset({"lume_pva_apg", "pcaspy"})

#: Only dotted names rooted at one of these are checked. Everything else in
#: backticks — a config key, a CLI verb, a PV name — is out of scope.
_IMPORTABLE_ROOTS = ("lume", "osprey")

#: A dotted literal ending in one of these is a filename, not a Python symbol:
#: ``machine.json``, ``osprey.yaml``. Matched case-insensitively on the final
#: segment.
_FILE_LIKE_TAILS = frozenset(
    {
        "cfg",
        "html",
        "j2",
        "json",
        "lock",
        "md",
        "png",
        "py",
        "rst",
        "sh",
        "svg",
        "toml",
        "txt",
        "yaml",
        "yml",
    }
)


def _page_literals() -> list[str]:
    """Every inline literal on the page, in order. Empty when the page is absent."""
    page = _REPO_ROOT / _PAGE
    if not page.is_file():
        return []
    return _LITERAL_PATTERN.findall(page.read_text(encoding="utf-8"))


def _looks_like_repo_path(literal: str) -> bool:
    return literal.startswith(_PATH_PREFIXES) and " " not in literal


def _looks_like_dotted_symbol(literal: str) -> bool:
    """True for ``osprey.pkg.Symbol`` shapes; false for paths, keys and filenames."""
    if any(ch in literal for ch in " /\\=(),:") or "." not in literal:
        return False
    segments = literal.split(".")
    if len(segments) < 2:
        return False
    if not segments[0].startswith(_IMPORTABLE_ROOTS):
        return False
    if segments[-1].lower() in _FILE_LIKE_TAILS:
        return False
    return all(segment.isidentifier() and not keyword.iskeyword(segment) for segment in segments)


def _missing_paths() -> list[str]:
    """Every cited ``src/``/``packages/``/``tests/`` literal that resolves to nothing."""
    missing: list[str] = []
    for literal in _page_literals():
        if not _looks_like_repo_path(literal):
            continue
        cited = _LINE_SUFFIX.sub("", literal).rstrip("/")
        if any(ch in cited for ch in _GLOB_CHARS):
            if not list(_REPO_ROOT.glob(cited)):
                missing.append(f"{literal} (glob matched no file)")
            continue
        if not (_REPO_ROOT / cited).exists():
            missing.append(literal)
    return missing


def _symbol_results() -> tuple[list[str], list[str]]:
    """``(failures, skips)`` for every cited dotted name under ``lume``/``osprey``.

    A failure is a pointer that does not resolve. A skip is a pointer into a
    stack whose wheel is not installable on this platform — reported so the
    coverage gap is visible in the run rather than silently counted as a pass.
    """
    failures: list[str] = []
    skips: list[str] = []
    for literal in _page_literals():
        if not _looks_like_dotted_symbol(literal):
            continue
        module_name, _, attribute = literal.rpartition(".")
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            if root in _PLATFORM_GATED_MODULES:
                skips.append(f"{literal} (needs {root}, published for linux-x86_64 only)")
            else:
                failures.append(f"{literal} (no module {module_name!r}: {exc})")
            continue
        except ImportError as exc:  # pragma: no cover - a broken module, not a stale pointer
            failures.append(f"{literal} (importing {module_name!r} failed: {exc})")
            continue
        if hasattr(module, attribute):
            continue
        # A pointer may name a submodule that the parent package does not
        # import eagerly; that is still a valid pointer, so try it as a module
        # before calling the literal stale.
        try:
            importlib.import_module(literal)
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            if root in _PLATFORM_GATED_MODULES:
                skips.append(f"{literal} (needs {root}, published for linux-x86_64 only)")
            else:
                failures.append(f"{literal} (module {module_name!r} has no {attribute!r})")
        except ImportError as exc:  # pragma: no cover - defensive
            failures.append(f"{literal} (importing {literal!r} failed: {exc})")
    return failures, skips


def test_every_cited_repo_path_exists() -> None:
    """RULE: a path in backticks on the extending page must exist in the repo."""
    missing = _missing_paths()
    assert missing == [], (
        f"{_PAGE} sends developers to files that do not exist. Every ``src/…``, "
        "``packages/…`` or ``tests/…`` literal on that page must resolve to a real "
        "path in this repo (a ``:LINE`` suffix and a trailing ``/`` are allowed; a "
        "glob must match at least one file). Broken pointers:\n"
        + "\n".join(f"  {entry}" for entry in missing)
    )


def test_every_cited_symbol_imports() -> None:
    """RULE: a dotted ``lume``/``osprey`` name in backticks must actually import."""
    failures, skips = _symbol_results()
    assert failures == [], (
        f"{_PAGE} names Python symbols that no longer exist. Every dotted "
        "``lume…``/``osprey…`` literal on that page must import: the module prefix "
        "via importlib, the final segment via getattr. Broken pointers:\n"
        + "\n".join(f"  {entry}" for entry in failures)
    )
    if skips:
        pytest.skip(
            "some pointers name the virtual-accelerator stack, whose wheels are "
            "published for linux-x86_64 only and are absent on this platform:\n"
            + "\n".join(f"  {entry}" for entry in skips)
        )
