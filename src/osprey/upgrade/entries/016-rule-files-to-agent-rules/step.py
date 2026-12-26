"""Move the rule files a build holds as the deployment's own into ``agent/rules/``.

A build is ``build/`` or a login render its ``config.yml`` names. Each rule file
the deployment owns there is written to ``agent/rules/`` and deleted from the
build; one named like an OSPREY text takes the form of a copy, its body under
frontmatter that states ``based_on`` alone. The ownership entries of rules and
of ``CLAUDE.md`` go, and a claimed ``CLAUDE.md`` is copied under ``var/`` first,
because the next build composes that file. Copies of an OSPREY text already in
``agent/rules/`` that do not state ``based_on`` are rewritten in place.

A file whose place in ``agent/rules/`` holds different text stays, with its
ownership entry, and so does everything behind a link, in another repository,
or in a build whose ``config.yml`` cannot be read;
``rule-files-to-agent-rules-by-hand`` lists what is left.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_BUILD = "build"
_CONFIG = "config.yml"
_MANIFEST = ".osprey-manifest.json"
_RULES = ".claude/rules"
_PIECES = "agent/rules"
_FACILITY = "facility.md"
_CLAUDE_MD = "CLAUDE.md"
_CLAUDE_MD_CLAIM = "claude-md"
_CLAUDE_MD_COPIES = "var/agent_data/claude-md"

_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n+", re.DOTALL)
_HEAD = re.compile(r"\A---\n(.*?)^---$", re.DOTALL | re.MULTILINE)
_BASED_ON = re.compile(r"^based_on:", re.MULTILINE)

#: The digest of every facility description a build wrote, its whitespace collapsed.
_SEEDED_FACILITY = (
    "7c00979772228c22eeecfad74dcdcdaf3655fc85909c57dad6dc42cf1a74f719",
    "ef004cde96afaebd5952320d975574c3cb4d067804cfa4556b145503b2d505da",
)

#: Every OSPREY text a file in ``agent/rules/`` may be a copy of, and the
#: ``based_on`` such a copy states: the SHA-256 of the text's body.
_FACTS = {
    "artifacts": "cc1659cc5f9d7330e676677945e86229874a1a7c43d88034d63c89721d51883d",
    "channel-finder-assistant": "3a98e372b4db045f3258b5e63178025ef4910546b5f79af8c2126e8d447a5e72",
    "context-management": "65eb64d3478f35a4dd11f757c46dd63b6270cc916f5882ce19db193316f316b3",
    "control-assistant": "faae608b0fe4ff95996ce6334df1a551c98d2df2094bff7f13b0cef8bc23ad48",
    "control-system-directory": "3b280b32720947e5526107cd22e75048e2d8802cf0547c12335cb71af009b4d0",
    "control-system-directory-curated": "4794c009169908e59e3f4034de7a5c4578ce129a99120b33843a52583520c53f",
    "control-system-directory-curated-finder": "b6b39b25947b2b1711287554a33f445be307670214e5771c8b02a01656484b54",
    "control-system-directory-fleet": "e2af07c9a9d9660a3239ebae3db128ac58c56fd41d4cf594a13a3344c5e3e9fd",
    "control-system-directory-health-channels": "10539c42dbb99de15ceb99de29ac4463b053440cd27432c5b9b10c2b3add1e87",
    "control-system-directory-names": "742c9992b4225d92170af56a488a5692f6919585df2ec0b57c2356283a3e7756",
    "control-system-directory-open": "4691c3a48798f342e2dee4313042ecfba38f37cbf92967a143e483b7121c6566",
    "control-system-directory-server-page": "07f5741ea048b49940a1167aac54ae6e1a05f10c6620ef2edf2ef204a4dc5c65",
    "control-system-safety": "8c1d89a28aa0d26dd64e95837b014601bac05e18c8eca2b3a49ea66342bc395a",
    "error-diagnosis": "ad37139052577b6b2d6ac11c8912efe082c554dcb018810fdc04d7b9748ab946",
    "error-handling": "37bbad8d98cd694203548783fbd85232368e3801eb61de57533e794a21aaef11",
    "facility": "c0744b5c44f3c0b76f22d35442e010c43e57f55bbfe693968e4c405f1ac8c377",
    "facility-tools": "817f589f004e3648e5d6706565becb8bcbde69fe8df0af0c397369ea893465e0",
    "facility-tools-as-built": "4a3b5c41e85a12f0fe56643ce21c3f635573c8ee5a6c64fc676d15e69ff3824a",
    "facility-tools-structure": "69f32a5032821f72d62797bc335b7e04cef726100c376fa80ccf20e0b76fcf89",
    "helper-roster": "bb7c2f7ff38acb60bdef224e3b6ff90c3ea6fce348ea969013c3824e79304fe6",
    "helper-roster-list": "991a893a830395ef097d934fa69df6436f14ecc7b1f09f99f00b9b1f535b266a",
    "identity": "bc758c15f298c05e0b4bda0742c7507cea716c44b0dd464481cf0c3210b9b9aa",
    "knowledge-assistant": "bf99c20e14fbef66a8edf7e47041f932bf6a307c7b144cf70486fb86b0d82a12",
    "logbook-assistant": "d218504b92b4c40c915919c6fca2be2452404b61659d644615d5bb92af139a28",
    "logbook-assistant-confinement": "ea11fcad4552498df34cd1605856ff761dfa6d46980edd39ca186fbc338dd4cd",
    "logbook-assistant-confinement-sql": "6071025736e9cbef644549792eb47ebbb38245e7e3774db86690ecc686396233",
    "logbook-assistant-confinement-tools": "0ba265c5424fe08fc14d38681bdf2210f2144663ea15c2d8e0a335a31f6946c8",
    "logbook-assistant-deep-research": "e55f2943305310124c441f6c4b05e9f34c8faa473566355d75d1dd56a8ba8fda",
    "logbook-assistant-output": "a88f27246b2c57fce05572f5f33b9fb8c99f62866ac97aaee56f89c02ca0750a",
    "logbook-assistant-pictures": "a8a86dba08211673c39d6b1648b9702cd12b169f319305fa3d2de22621495f73",
    "logbook-assistant-pictures-caption": "a4bcce36234e6d0c295574570704e9c76bc98e66804c148265d6ae41806daed6",
    "logbook-assistant-pictures-content": "cfd135f3834f1be5f2d44d1b444d85549bd840cf0bd31fbcf72151270df16d32",
    "logbook-assistant-pictures-keep": "370fcbaa92cac40bc44d83190b6c64ce68d8295e0b76b1b1103dd68d5e367d24",
    "logbook-assistant-pictures-show": "6d0f13c12eb36d62d41088be84b038e2c4153f62e8276384dd65d9080ef2dab1",
    "logbook-assistant-pictures-view": "5fea2da617581544f1b008c62b408706ff6ac5d435fa748c9f9651301d646151",
    "logbook-assistant-search": "c69d64108e600facd0f7c50a04e07797e6964e8a97eaadb70cc086e8f830025b",
    "logbook-assistant-search-browse": "bf4cd78e6a86e6908baa0c1252f53254ef4ced354cfbb19fd292861d5314b889",
    "logbook-assistant-search-pictures": "ca448342a211729d9386a047367b4e6119dded17ffb83ba504054f2cad4d55d9",
    "logbook-assistant-search-pictures-view": "9d8c60be4172074bdb8fef427d795b00766cb2d5c3bf522f952f220ad972d141",
    "logbook-assistant-search-sql": "e3907008c33ccfe03f20b094f674d89ca4fe1357ef52fc4941bb6d425039228a",
    "logbook-assistant-tools-attachment-view": "934e6bafa0943643ea31062da72c54cf789ecf78e54507db8054353481520618",
    "logbook-assistant-tools-authoring": "5e358580f5fd1c806064c0aed01d76847329c3171e523e3e41534ea3ece197bb",
    "logbook-assistant-tools-browse": "afc7acbd705b5192fcc253a4c2dd54792f323c5f94dcef5120212bcec053130d",
    "logbook-assistant-tools-keep-picture": "5e22c286ab75b30a29354e4cda9ad8cfee682963d9e32b0159eddca9725b1ae1",
    "logbook-assistant-tools-showing": "dede4e3a8eeea5cdf0373d8fc57a12ee39c280ac6ef4e269a6cf2b6a0537a37f",
    "logbook-assistant-tools-sql": "9f39129eb2614dbaacdc545e1ad641c36762f0343631868d803f523c629d2eb3",
    "logbook-assistant-tools-workspace": "59da5660236bea7658bd7d49dc4cbb3e2c43c180b6da2d3acd3bfb49bfa28953",
    "measurements": "1eafbd62b897be97baf91313626b8cb4a5b8234d7217372374194612e20a8e4d",
    "opcua-safety": "5da69eae05e2a726569a6b8adea5933af079df0ed0ce3e87bcd80b7bcbb3106b",
    "safety": "fc3058096a379f6b8cf3403255eeffffdd8cb3b227810d462cce089735b7f87b",
    "single-pass-models": "ddeb0c41f0d547024f0a52a29c41bd2461897364595ab34d36f0613645e7c57e",
    "single-pass-models-lattice": "cf5b631695afd6b0c389e7a3cb4b2c8c6d959051971e4abb6cf337250d5aa18a",
    "single-pass-models-lattice-pyat": "c67aa1ec61da78fa0e0c50473f555bae5b198079920fb6a0202005780fea7318",
    "single-pass-models-pyat": "feae433da565ec5ebc454fa067c8e4a828e56635864fda3c49217e5dfa142446",
    "target-roster": "49de64432da950968cc44870789812ac4d830688e26706ca681d24e651763a99",
    "target-roster-machines": "a042c310eb17e7fb12b52522870d83ca9a3d17f2974fdcee53b3204bb857d53c",
    "timezone": "c46c4da6800273e45a2ee2c182607c984a870862bc862c72d7e98dafe263057a",
    "workflows": "1c2e4e69fed416deb4304a571c45d2c11c0ba9609b0fac1407cf6a9f764f1b37",
}


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    for render in _render_dirs(root):
        config = _config(render)
        if config is not None and _writable(render / _CONFIG, root):
            _move_own_files(root, render, config, changes)
    _rewrite_copies(root, changes)
    return changes


def _move_own_files(
    root: Path, render: Path, config: dict[Any, Any], changes: dict[str, bytes | None]
) -> None:
    claims = _claims(render, config)
    kept: set[str] = set()
    for rel in _own_rule_files(render, claims):
        if not _move_rule_file(root, render / _RULES / rel, rel, changes):
            kept.update(claim for claim in claims if _covers(claim, rel))
    retired = {claim for claim in claims if claim == "rules" or claim.startswith("rules/")} - kept
    if _keep_claude_md(root, render, claims, changes):
        retired.update(claim for claim in claims if claim.startswith(_CLAUDE_MD_CLAIM))
    _drop_listed(root, render, config, retired, changes)
    _drop_recorded(root, render, retired, changes)


def _move_rule_file(root: Path, source: Path, rel: str, changes: dict[str, bytes | None]) -> bool:
    """Plan the move of one rule file; False when it has to stay."""
    place = f"{_PIECES}/{rel}"
    text = _text(source)
    if text is None or not _writable(source, root):
        return False
    planned = changes.get(place)
    if planned is not None:
        held = planned.decode("utf-8").replace("\r\n", "\n")
    elif os.path.lexists(root / place):
        there = _text(root / place)
        if there is None:
            return False
        held = there
    elif _writable(root / place, root):
        changes[place] = _piece(rel.removesuffix(".md"), source.read_bytes())
        changes[source.relative_to(root).as_posix()] = None
        return True
    else:
        return False
    if not _same(rel.removesuffix(".md"), text, held):
        return False
    changes[source.relative_to(root).as_posix()] = None
    return True


def _keep_claude_md(
    root: Path, render: Path, claims: list[str], changes: dict[str, bytes | None]
) -> bool:
    """Plan the copy of a claimed ``CLAUDE.md``; False when its text would not be kept."""
    source = render / _CLAUDE_MD
    claimed = any(claim.startswith(_CLAUDE_MD_CLAIM) for claim in claims)
    if not claimed or not source.is_file():
        return True
    content = source.read_bytes()
    copy = root / _CLAUDE_MD_COPIES / source.relative_to(root)
    if os.path.lexists(copy):
        return copy.is_file() and copy.read_bytes() == content
    if not _writable(copy, root):
        return False
    changes[copy.relative_to(root).as_posix()] = content
    return True


def _drop_listed(
    root: Path,
    render: Path,
    config: dict[Any, Any],
    retired: set[str],
    changes: dict[str, bytes | None],
) -> None:
    """Take the *retired* entries out of the ``scaffold.user_owned`` list of the configuration."""
    listed = _listed(config)
    left = [name for name in listed if not (isinstance(name, str) and name in retired)]
    if left == listed:
        return
    path = render / _CONFIG
    text = path.read_bytes().decode("utf-8")
    node: yaml.Node | None = yaml.compose(text, Loader=yaml.SafeLoader)
    for key in ("scaffold", "user_owned"):
        node = _value(node, key)
    if not isinstance(node, yaml.SequenceNode):
        return
    if node.flow_style or not left:
        flow = yaml.safe_dump(left, default_flow_style=True, width=float("inf")).strip()
        end = (node if node.flow_style else node.value[-1]).end_mark.index
        rewritten = f"{text[: node.start_mark.index].rstrip()} {flow}{text[end:]}"
    else:
        rewritten = text
        for item in reversed(node.value):
            if isinstance(item, yaml.ScalarNode) and item.value in retired:
                start = text.rfind("\n", 0, item.start_mark.index) + 1
                end = text.find("\n", item.end_mark.index) + 1 or len(text)
                rewritten = rewritten[:start] + rewritten[end:]
    scaffold = {**config["scaffold"], "user_owned": left}
    try:
        whole = yaml.safe_load(rewritten) == {**config, "scaffold": scaffold}
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):  # a block that holds itself has no end to compare
        whole = False
    if whole:
        changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")


def _value(node: yaml.Node | None, name: str) -> yaml.Node | None:
    for key, value in node.value if isinstance(node, yaml.MappingNode) else ():
        if key.value == name:
            return value
    return None


def _drop_recorded(
    root: Path, render: Path, retired: set[str], changes: dict[str, bytes | None]
) -> None:
    """Take the *retired* entries out of the render's manifest."""
    recorded = _recorded(render)
    left = {name: value for name, value in recorded.items() if name not in retired}
    path = render / _MANIFEST
    if left == recorded or not _writable(path, root):
        return
    manifest = json.loads(path.read_bytes().decode("utf-8"))
    if left:
        manifest["user_owned"] = left
    else:
        del manifest["user_owned"]
    changes[path.relative_to(root).as_posix()] = (json.dumps(manifest, indent=2) + "\n").encode()


def _rewrite_copies(root: Path, changes: dict[str, bytes | None]) -> None:
    """Give every copy of an OSPREY text in ``agent/rules/`` its ``based_on``."""
    for name in _FACTS:
        place = f"{_PIECES}/{name}.md"
        path = root / place
        if place in changes or not path.is_file() or not _writable(path, root):
            continue
        text = _text(path)
        if text is None:
            continue
        head = _HEAD.match(text)
        if head is None or not _BASED_ON.search(head.group(1)):
            changes[place] = _piece(name, path.read_bytes())


def _piece(name: str, content: bytes) -> bytes:
    """*content* as the file of the rule *name*: a copy of an OSPREY text states ``based_on``."""
    if name not in _FACTS:
        return content
    text = content.decode("utf-8")
    body = _body(text.replace("\r\n", "\n"))
    copy = f"---\nbased_on: {_FACTS[name]}\n---\n\n{body}"
    return (copy.replace("\n", "\r\n") if "\r\n" in text else copy).encode("utf-8")


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* lies in this repository itself, behind no link and in no other repository."""
    step = root
    for part in path.relative_to(root).parts:
        if step != root and os.path.lexists(step / ".git"):
            return False
        step = step / part
        if step.is_symlink():
            return False
    return all(parent.is_dir() for parent in path.parents if os.path.lexists(parent))


# ── The renders and what each holds as the deployment's own ──────────────────


def _render_dirs(root: Path) -> list[Path]:
    """``build/`` and every login render its ``config.yml`` names, inside *root*."""
    build = root / _BUILD
    if not (build / _CONFIG).is_file():
        return []
    found = [build]
    node = _config(build)
    for key in ("modules", "web_terminals", "renders"):
        node = node.get(key) if isinstance(node, dict) else None
    for spec in node.values() if isinstance(node, dict) else ():
        named = spec.get("project_path") if isinstance(spec, dict) else None
        if not isinstance(named, str):
            continue
        render = Path(os.path.normpath(root / named))
        inside = render != root and render.is_relative_to(root)
        if inside and render not in found and (render / _CONFIG).is_file():
            found.append(render)
    return found


def _config(render: Path) -> dict[Any, Any] | None:
    """The render's configuration, or None when it cannot be read."""
    try:
        document = yaml.safe_load((render / _CONFIG).read_bytes().decode("utf-8"))
    except (OSError, *_UNREADABLE):
        return None
    if not _in_form(document):
        return None
    return document or {}


def _in_form(document: Any) -> bool:
    """Whether the blocks that name the renders and the list of claims are what a build writes."""
    if not isinstance(document, dict | None):
        return False
    node, scaffold = document, (document or {}).get("scaffold")
    for key in ("modules", "web_terminals", "renders"):
        node = (node or {}).get(key)
        if not isinstance(node, dict | None):
            return False
    if not all(isinstance(spec, dict | None) for spec in (node or {}).values()):
        return False
    if not isinstance(scaffold, dict | None):
        return False
    listed = (scaffold or {}).get("user_owned")
    return isinstance(listed, list | None) and not any(
        isinstance(name, dict | list) for name in listed or ()
    )


def _listed(config: dict[Any, Any]) -> list[Any]:
    """The list ``scaffold.user_owned`` of a configuration."""
    scaffold = config.get("scaffold")
    listed = scaffold.get("user_owned") if isinstance(scaffold, dict) else None
    return listed if isinstance(listed, list) else []


def _recorded(render: Path) -> dict[str, Any]:
    """The ownership entries the render's manifest records."""
    try:
        manifest = json.loads((render / _MANIFEST).read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        return {}
    recorded = manifest.get("user_owned") if isinstance(manifest, dict) else None
    return recorded if isinstance(recorded, dict) else {}


def _claims(render: Path, config: dict[Any, Any]) -> list[str]:
    return [name for name in (*_listed(config), *_recorded(render)) if isinstance(name, str)]


def _own_rule_files(render: Path, claims: list[str]) -> list[str]:
    """The files under ``.claude/rules/`` that are the deployment's own, below that directory.

    An entry of *claims* makes a file its own, and an entry naming a directory
    every file in it. The facility description needs none once it is edited:
    a build wrote it once and never again.
    """
    rules = render / _RULES
    return sorted(
        rel
        for path in rules.rglob("*")
        if path.is_file()
        for rel in (path.relative_to(rules).as_posix(),)
        if any(_covers(claim, rel) for claim in claims)
        or (rel == _FACILITY and not _is_seeded(path))
    )


def _covers(claim: str, rel: str) -> bool:
    """Whether the ownership entry *claim* names the rule file *rel* or a directory it is in."""
    owned = f"rules/{rel.removesuffix('.md')}"
    return claim == owned or f"rules/{rel}".startswith(f"{claim}/")


def _is_seeded(path: Path) -> bool:
    """Whether the facility description still holds the text a build wrote."""
    text = _text(path)
    if text is None:
        return False
    words = " ".join(_body(text).split())
    return hashlib.sha256(words.encode("utf-8")).hexdigest() in _SEEDED_FACILITY


# ── A text in the form of a piece ────────────────────────────────────────────


def _text(path: Path) -> str | None:
    """The text of *path* with ``\\n`` line ends, or None when it is not UTF-8 text."""
    try:
        return path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return None


def _body(text: str) -> str:
    return _FRONTMATTER.sub("", text, count=1)


def _same(name: str, text: str, other: str) -> bool:
    """Whether two texts of the rule *name* say the same; a copy says nothing in its frontmatter."""
    return _body(text) == _body(other) if name in _FACTS else text == other
