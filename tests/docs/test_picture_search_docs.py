"""The picture-search guide states the values the code and the packaged files hold.

``docs/source/how-to/ariel/picture-search.rst`` documents the site-run
llama-server command, the format table, the ``llama-cpp`` provider entry, the
limits and the upgrade notes. Each pinned fact here is compared
against its source of truth (the format registry, the presets, the packaged
``providers.yml``, the CLI's ``--force`` refusal) rather than a literal copied
into the test, so a change on either side fails here first.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import yaml

from osprey.imaging.formats import RENDITION_MAX_BYTES, RENDITION_MAX_SIDE, ROWS
from osprey.models.providers.llama_cpp import LLAMA_CPP_DEFAULT_MODEL
from osprey.services.ariel_search.attachments.copy import BYTE_BUDGET_FILES, COPY_MAX_PER_ENTRY
from osprey.services.ariel_search.cli_operations import FORCE_REFUSAL, _held_lock_line
from osprey.services.ariel_search.database.attachment_text_migration import (
    UPSTREAM_CAPTION_JSONPATH,
)
from osprey.services.ariel_search.enhancement.image_caption.module import (
    DEFAULT_MAX_IMAGES_PER_ENTRY,
    DEFAULT_TIMEOUT_SECONDS,
    VISIBLE_TEXT_MARKER,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DOCS = _REPO_ROOT / "docs" / "source"
_GUIDE = _DOCS / "how-to" / "ariel" / "picture-search.rst"
_INGESTION = _DOCS / "how-to" / "ariel" / "data-ingestion.rst"
_PROFILES = _REPO_ROOT / "src" / "osprey" / "profiles"
_PRESETS = ("demo",)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    """*text* with every whitespace run collapsed to one space."""
    return re.sub(r"\s+", " ", text)


def _code_blocks(text: str) -> list[str]:
    """The dedented bodies of every ``.. code-block::`` in *text*."""
    blocks: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = re.match(r"^(\s*)\.\. code-block::", lines[i])
        if not match:
            i += 1
            continue
        indent = len(match.group(1))
        i += 1
        body: list[str] = []
        while i < len(lines):
            line = lines[i]
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            body.append(line)
            i += 1
        blocks.append(textwrap.dedent("\n".join(body)).strip("\n"))
    return blocks


def _section(text: str, title: str) -> str:
    """The body of the ``=``-underlined section *title*, up to the next one."""
    match = re.search(rf"^{re.escape(title)}\n=+\n(.*?)(?=^[^\n]+\n=+\n|\Z)", text, re.M | re.S)
    assert match, f"section {title!r} missing from {_GUIDE.name}"
    return match.group(1)


def _command() -> str:
    commands = [b for b in _code_blocks(_text(_GUIDE)) if b.startswith("llama-server ")]
    assert len(commands) == 1, "the guide documents exactly one llama-server command"
    return commands[0]


def _preset_config(name: str) -> dict:
    data = yaml.safe_load(_text(_PROFILES / "presets" / f"{name}.yml"))
    return data["config"]


# -- the documented command ------------------------------------------------


def test_command_alias_is_the_presets_model() -> None:
    match = re.search(r"--alias (\S+)", _command())
    assert match, "the command carries --alias"
    alias = match.group(1)
    assert alias == "qwen3-vl-embedding-2b"
    assert alias == LLAMA_CPP_DEFAULT_MODEL
    for preset in _PRESETS:
        model = _preset_config(preset)["ariel.enhancement_modules.image_embedding.model"]
        assert alias == model, preset


def test_build_is_static_and_carries_no_retired_flags() -> None:
    builds = [b for b in _code_blocks(_text(_GUIDE)) if "cmake -B build" in b]
    assert len(builds) == 1
    assert "-DBUILD_SHARED_LIBS=OFF" in builds[0]
    assert "LLAMA_CURL" not in builds[0]
    assert "GGML_METAL" not in builds[0]


# -- the format table --------------------------------------------------------


def test_format_table_equals_the_registry() -> None:
    section = _section(_text(_GUIDE), "Picture formats")
    documented = re.findall(r"^\s+\* - ``(\w+)``\n\s+- (accepted|reserved)\b", section, re.M)
    assert documented == [(name, row.status) for name, row in ROWS.items()]


def test_format_table_mime_types_equal_the_registry() -> None:
    section = _flat(_section(_text(_GUIDE), "Picture formats"))
    for row in ROWS.values():
        for mime in row.mimes:
            assert f"``{mime}``" in section, mime


# -- the provider entry ------------------------------------------------------


def test_llama_cpp_stanza_equals_the_packaged_entry() -> None:
    packaged = yaml.safe_load(_text(_PROFILES / "providers.yml"))["providers"]["llama-cpp"]
    stanzas = [
        yaml.safe_load(block)
        for block in _code_blocks(_text(_GUIDE))
        if block.startswith("providers:") and "llama-cpp:" in block
    ]
    assert len(stanzas) == 1
    assert stanzas[0] == {"providers": {"llama-cpp": packaged}}


# -- upgrade notes ------------------------------------------------------------


def _upgrade_notes() -> str:
    return _flat(_section(_text(_GUIDE), "Upgrade notes"))


def test_upgrade_note_profile_lines_match_the_presets() -> None:
    section = _section(_text(_GUIDE), "Upgrade notes")
    blocks = [b for b in _code_blocks(section) if b.startswith("config:")]
    assert len(blocks) == 1
    shown = yaml.safe_load(blocks[0])["config"]
    for preset in _PRESETS:
        config = _preset_config(preset)
        for key, value in shown.items():
            assert config[key] == value, (preset, key)


def test_upgrade_note_count_query_is_the_fold_predicate() -> None:
    query = (
        f"SELECT count(*) FROM enhanced_entries WHERE attachments @? '{UPSTREAM_CAPTION_JSONPATH}'"
    )
    assert query in _code_blocks(_text(_GUIDE))


def test_upgrade_note_carries_the_force_refusal() -> None:
    assert FORCE_REFUSAL in _upgrade_notes()


# -- watcher, limits and the agent's show rule -----------------------------------


def test_guide_quotes_the_held_lock_line() -> None:
    assert f"``{_held_lock_line('image_caption')}``" in _flat(_text(_GUIDE))


def test_limits_state_the_code_defaults_and_fixed_values() -> None:
    limits = _flat(_section(_text(_GUIDE), "Limits"))
    assert (
        f"``ariel.enhancement_modules.image_caption.max_images_per_entry`` (default {DEFAULT_MAX_IMAGES_PER_ENTRY})"
        in limits
    )
    assert (
        f"``ariel.enhancement_modules.image_caption.timeout_seconds`` (default {DEFAULT_TIMEOUT_SECONDS})"
        in limits
    )
    assert f"At most {COPY_MAX_PER_ENTRY} files are copied per entry" in limits
    assert f"at most {BYTE_BUDGET_FILES} x ``max_file_mb`` bytes" in limits
    assert f"at most {RENDITION_MAX_SIDE} px on its longest side" in limits
    assert f"{RENDITION_MAX_BYTES / (1024 * 1024):g} MiB" in limits
    assert "Open original" in limits


def test_ingestion_caption_prompt_example_keeps_what_the_module_needs() -> None:
    blocks = [
        yaml.safe_load(b)
        for b in _code_blocks(_text(_INGESTION))
        if "image_caption:" in b and "prompt_template" in b
    ]
    assert len(blocks) == 1
    prompt = blocks[0]["ariel"]["enhancement_modules"]["image_caption"]["prompt_template"]
    assert "{text}" in prompt
    assert f'"{VISIBLE_TEXT_MARKER}"' in prompt
    assert "Copy only what you can read, never complete a name from this list." in prompt
    assert "(example list)" in prompt
