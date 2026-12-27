"""The instruction files of the deployment's own that no session reads, one sentence each.

Named are every rule file of the deployment's own that a build still holds in
its ``.claude/rules/``, whatever ``agent/rules/`` holds beside it, every
``CLAUDE.md`` of its own, in a build or kept under ``var/``, and every file in
``agent/rules/`` the build refuses: for its place, its kind, its name, its
frontmatter or its text. An ownership entry whose file is gone protects nothing
and is not named, and neither is a copy without frontmatter, which is read as it
is.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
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

#: The rules the build has for a file in ``agent/rules/``.
_PIECE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_PERSON = "person-"
_BASED_ON = "based_on"
_OWN_KEYS = ("audience", "read", "description", "logins")
_AUDIENCES = ("everyone", "main")
_READS = ("always", "on-demand")
_TEMPLATE_MARKS = ("{{", "{%", "{#")
_SHARED_TEXT = "agent/context/base.md"
#: The shared web-terminal text, which has a place of its own, and its retired file.
_SHARED_NAMES = ("web-terminal-base", "web-terminal-context")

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

#: Every other OSPREY text a file in ``agent/rules/`` replaces when it has its name.
_PARTS = """
control-system-safety-connections control-system-safety-write-switch helper-channel-finder
helper-channel-finder-directory helper-channel-finder-graph
helper-channel-finder-graph-terminology helper-channel-finder-guidelines
helper-channel-finder-hierarchical helper-channel-finder-hierarchical-absent
helper-channel-finder-hierarchical-levels helper-channel-finder-hierarchical-levels-discover
helper-channel-finder-hierarchical-levels-every
helper-channel-finder-hierarchical-levels-known
helper-channel-finder-hierarchical-levels-left-out
helper-channel-finder-hierarchical-levels-navigate
helper-channel-finder-hierarchical-selection helper-channel-finder-hierarchical-terminology
helper-channel-finder-hierarchical-terminology-by-number
helper-channel-finder-hierarchical-terminology-classes
helper-channel-finder-hierarchical-terminology-conventions
helper-channel-finder-hierarchical-terminology-no-classes
helper-channel-finder-hierarchical-terminology-table
helper-channel-finder-hierarchical-terminology-tree
helper-channel-finder-hierarchical-verification helper-channel-finder-in-context
helper-channel-finder-in-context-terminology
helper-channel-finder-in-context-terminology-classes
helper-channel-finder-in-context-terminology-guidance
helper-channel-finder-in-context-terminology-no-classes
helper-channel-finder-in-context-terminology-table helper-channel-finder-middle-layer
helper-channel-finder-middle-layer-terminology
helper-channel-finder-middle-layer-terminology-classes
helper-channel-finder-middle-layer-terminology-navigation
helper-channel-finder-middle-layer-terminology-no-classes
helper-channel-finder-middle-layer-terminology-table helper-data-visualizer
helper-facility-knowledge helper-facility-knowledge-concept-links
helper-facility-knowledge-graph helper-facility-knowledge-graph-answering
helper-facility-knowledge-graph-submitting helper-facility-knowledge-graph-terminology
helper-graph-snapshot helper-graph-terminology helper-handback helper-handback-artifact-body
helper-handback-pictures helper-logbook-attachments helper-logbook-attachments-caption
helper-logbook-attachments-content helper-logbook-attachments-hand-back
helper-logbook-attachments-heading helper-logbook-attachments-view
helper-logbook-deep-research helper-logbook-deep-research-analysis
helper-logbook-deep-research-guidelines helper-logbook-deep-research-guidelines-batch
helper-logbook-deep-research-guidelines-sql helper-logbook-deep-research-rules
helper-logbook-deep-research-search helper-logbook-deep-research-search-refining
helper-logbook-deep-research-search-sql helper-logbook-deep-research-tools
helper-logbook-deep-research-tools-attachment-view
helper-logbook-deep-research-tools-reading helper-logbook-deep-research-tools-sql
helper-logbook-search helper-logbook-search-strategy helper-logbook-search-synthesis
helper-logbook-search-tools helper-logbook-search-tools-attachment-view
helper-pyat-specialist helper-pyat-specialist-channels helper-pyat-specialist-element-access
helper-pyat-specialist-element-access-by-name
helper-pyat-specialist-element-access-by-name-line
helper-pyat-specialist-element-access-by-name-ring
helper-pyat-specialist-element-access-by-type-line
helper-pyat-specialist-element-access-by-type-ring
helper-pyat-specialist-element-access-missing-name helper-pyat-specialist-models
helper-pyat-specialist-models-line-deck helper-pyat-specialist-models-line-decks
helper-pyat-specialist-models-load helper-pyat-specialist-models-load-unloadable
helper-pyat-specialist-models-other helper-pyat-specialist-models-ring-deck
helper-pyat-specialist-models-ring-decks helper-pyat-specialist-models-single-pass-served
helper-pyat-specialist-optics helper-pyat-specialist-results
helper-pyat-specialist-ring-recipe helper-pyat-specialist-rules helper-pyat-specialist-scope
helper-pyat-specialist-scope-heavy-runs helper-pyat-specialist-single-pass
helper-pyat-specialist-single-pass-entrance output-style-control-operator
output-style-structural-answers skill-artifacts skill-artifacts-best-practices
skill-artifacts-creating-artifacts skill-artifacts-directing-user-attention
skill-artifacts-math-in-markdown-artifacts skill-artifacts-notebook-artifacts
skill-artifacts-plotting skill-artifacts-python-execution skill-artifacts-reuse-first
skill-artifacts-subagent-hand-backs skill-bluesky-plans
skill-bluesky-plans-checking-what-a-plan skill-bluesky-plans-reuse-first-author-only
skill-bluesky-plans-the-plans-this-deployment
skill-bluesky-plans-the-plans-this-deployment-authority
skill-bluesky-plans-the-plans-this-deployment-no-listing
skill-bluesky-plans-the-plans-this-deployment-none-visible
skill-bluesky-plans-the-plans-this-deployment-table
skill-bluesky-plans-the-plans-this-deployment-tier
skill-bluesky-plans-the-plans-this-deployment-unreadable
skill-bluesky-plans-what-the-subsystem-holds skill-canopy-operator
skill-canopy-panel-builder skill-canopy-screens skill-canopy-screens-finding-a-screen
skill-canopy-screens-finding-a-screen-tools-heading skill-canopy-screens-the-screens
skill-canopy-screens-the-screens-details skill-canopy-screens-the-screens-details-only
skill-canopy-screens-the-screens-none skill-control-system-connections
skill-control-system-connections-choosing-the-right-tool
skill-control-system-connections-choosing-the-right-tool-no-queue
skill-control-system-connections-choosing-the-right-tool-queue
skill-control-system-connections-choosing-the-right-tool-write-paths
skill-control-system-connections-measurements-through-the-queue
skill-control-system-connections-opcua-methods
skill-control-system-connections-prohibited-ca
skill-control-system-connections-prohibited-doocs
skill-control-system-connections-prohibited-generic
skill-control-system-connections-prohibited-opcua
skill-control-system-connections-prohibited-opcua-sync
skill-control-system-connections-prohibited-tango skill-control-system-connections-pvaccess
skill-control-system-connections-raw-put-refusal
skill-control-system-connections-why-this-matters
skill-control-system-connections-write-operations skill-demo-gallery skill-demo-ui
skill-diagnose skill-logbook-deep-research skill-logbook-deep-research-important-rules
skill-logbook-deep-research-important-rules-read-only
skill-logbook-deep-research-important-rules-search
skill-logbook-deep-research-important-rules-search-sql
skill-logbook-deep-research-phase-1-plan skill-logbook-deep-research-phase-2-search
skill-logbook-deep-research-phase-2-search-browse
skill-logbook-deep-research-phase-2-search-pictures
skill-logbook-deep-research-phase-2-search-sql skill-logbook-deep-research-phase-3-analyze
skill-logbook-deep-research-phase-4-synthesize skill-operating-bluesky-plans
skill-operating-optimizer skill-operating-optimizer-after-a-cancel-or
skill-operating-optimizer-bounds-on-periodic-variables skill-operating-optimizer-workflow
skill-operating-optimizer-workflow-no-panel skill-operating-optimizer-workflow-panel
skill-operating-optimizer-workflow-review skill-pyaml-tools
skill-pyaml-tools-correct-through-pyaml-correct
skill-pyaml-tools-measure-through-pyaml-measure
skill-pyaml-tools-measure-through-pyaml-measure-by
skill-pyaml-tools-measure-through-pyaml-measure-correctors
skill-pyaml-tools-measure-through-pyaml-measure-kinds
skill-pyaml-tools-measure-through-pyaml-measure-modulation
skill-pyaml-tools-measure-through-pyaml-measure-tail
skill-pyaml-tools-read-the-model-through skill-pyaml-tools-read-through-pyaml-in
skill-pyaml-tools-read-through-pyaml-in-tail skill-reported-events skill-session-report
skill-setup-mode skill-setup-mode-common-issues-catalog skill-setup-mode-config-reference
skill-setup-mode-config-reference-environment skill-setup-mode-diagnostic-protocol
skill-setup-mode-diagnostic-protocol-ask skill-setup-mode-diagnostic-protocol-compare
skill-setup-mode-diagnostic-protocol-container
skill-setup-mode-diagnostic-protocol-container-drafts
skill-setup-mode-diagnostic-protocol-drafts skill-setup-mode-diagnostic-protocol-host
skill-setup-mode-escalation-rules skill-setup-mode-hot-vs-cold-changes skill-test-ioc-safety
skill-test-ioc-safety-correct-startup-pattern skill-test-ioc-safety-db-file-authoring-rules
skill-test-ioc-safety-decision-tree-for-common skill-test-ioc-safety-stopping-a-test-ioc
skill-test-ioc-safety-the-six-rules skill-test-ioc-safety-validation-before-any-action
skill-test-ioc-safety-why-the-defaults-are skill-test-ioc-safety-why-this-matters
skill-writing-bluesky-plans
"""

#: The OSPREY texts computed from settings, which no file replaces.
_COMPUTED = """
helper-channel-finder-hierarchical-terminology-levels
helper-channel-finder-hierarchical-terminology-roles
helper-channel-finder-hierarchical-terminology-rows
helper-channel-finder-in-context-terminology-rows
helper-channel-finder-middle-layer-terminology-rows helper-pyat-specialist-models-decks
helper-pyat-specialist-models-unloadable helper-pyat-specialist-single-pass-decks
skill-bluesky-plans-the-plans-this-deployment-rows
skill-canopy-screens-finding-a-screen-tools skill-canopy-screens-the-screens-detail-list
skill-canopy-screens-the-screens-list
skill-pyaml-tools-measure-through-pyaml-measure-kind-list
skill-pyaml-tools-read-through-pyaml-in-single-pass skill-pyaml-tools-views
skill-setup-mode-config-reference-servers skill-setup-mode-diagnostic-protocol-profile
"""


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for render in _render_dirs(root):
        left.extend(_left_in_render(root, render))
    copies = root / _CLAUDE_MD_COPIES
    left.extend(
        f"`{path.relative_to(root).as_posix()}` is a `{_CLAUDE_MD}` you had claimed, and no "
        f"session reads it; carry what you still want into a file in `{_PIECES}/`, then delete "
        "this copy"
        for path in sorted(copies.rglob(_CLAUDE_MD))
        if path.is_file()
    )
    left.extend(_left_refused(root))
    return left


def _left_in_render(root: Path, render: Path) -> list[str]:
    here = render.relative_to(root).as_posix()
    config = _config(render)
    if config is None:
        if not any(path.is_file() for path in (render / _RULES).rglob("*")):
            return []
        return [
            f"`{here}/{_CONFIG}` cannot be read, so it does not say which files in "
            f"`{here}/{_RULES}/` are yours; move yours to `{_PIECES}/`, then delete that directory"
        ]
    claims = _claims(render, config)
    left = [_rule_file_left(root, render, rel) for rel in _own_rule_files(render, claims)]
    claimed = any(claim.startswith(_CLAUDE_MD_CLAIM) for claim in claims)
    if claimed and (render / _CLAUDE_MD).is_file():
        left.append(
            f"`{here}/{_CLAUDE_MD}` is your own text, and the next build replaces it; carry what "
            f"you still want into a file in `{_PIECES}/`, then delete `{here}/{_CLAUDE_MD}`"
        )
    return left


def _rule_file_left(root: Path, render: Path, rel: str) -> str:
    source = render / _RULES / rel
    here = source.relative_to(root).as_posix()
    place = f"{_PIECES}/{rel}"
    text, held = _text(source), _text(root / place)
    if text is not None and held is not None and _same(rel.removesuffix(".md"), text, held):
        return f"`{here}` says the same as `{place}`; delete `{here}`"
    if _refused(rel):
        return (
            f"`{here}` is your own, and `{_PIECES}/` takes only Markdown files directly in it; make "
            f"it one Markdown file directly in `{_PIECES}/`, or move it out of the build"
        )
    if not os.path.lexists(root / place):
        return f"`{here}` is your own text; move it to `{place}`"
    return (
        f"`{here}` is your own text and `{place}` holds different text; merge the two into "
        f"`{place}`, then delete `{here}`"
    )


def _left_refused(root: Path) -> list[str]:
    """The files in ``agent/rules/`` the build refuses.

    The build passes over a hidden file and everything in a hidden directory.
    """
    pieces = root / _PIECES
    if pieces.is_file():
        return [
            f"`{_PIECES}` is a file, and the build refuses it; move its text into a Markdown file "
            f"in a folder `{_PIECES}/`"
        ]
    left: list[str] = []
    for path in sorted(pieces.rglob("*")):
        rel = path.relative_to(pieces)
        if any(part.startswith(".") for part in rel.parts) or not path.is_file():
            continue
        place = f"{_PIECES}/{rel.as_posix()}"
        reason = _refused(rel.as_posix())
        if reason is None:
            left.extend(f"`{place}` {problem}" for problem in _problems(path))
        else:
            left.append(
                f"`{place}` {reason}, and the build refuses it; make it one "
                f"Markdown file directly in `{_PIECES}/`, or move it out of `{_PIECES}/`"
            )
    return left


def _problems(path: Path) -> list[str]:
    """Why the build refuses the Markdown file *path* directly in ``agent/rules/``, and the way out."""
    name = path.stem
    if not _PIECE_NAME.match(name):
        return [
            "has a name the build refuses; rename it to lower-case words joined by hyphens, "
            "for example `beam-operations.md`"
        ]
    if name.startswith(_PERSON):
        person = name.removeprefix(_PERSON)
        return [
            f"has a name kept for a person's own text; move that text to "
            f"`agent/context/{person}/extra.md`, or rename the file"
        ]
    if name in _SHARED_NAMES:
        return [
            f"has a name kept for the text every web-terminal login reads; move that text to "
            f"`{_SHARED_TEXT}`, or rename the file"
        ]
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ["cannot be read as UTF-8 text; save it as UTF-8, or move it out of the folder"]
    header, body = _header(text), _body(text)
    if header is None:
        return [
            "has frontmatter that is not a YAML mapping; correct the block between the `---` "
            "lines, or remove it"
        ]
    if not body.strip():
        return ["has no text; write the text, or delete the file"]
    marks = [
        f"holds the template mark `{mark}`, and no template is filled in here; write the plain text"
        for mark in _TEMPLATE_MARKS
        if mark in body
    ]
    return marks + _header_problems(name, header, body)


def _header(text: str) -> dict[str, Any] | None:
    """The frontmatter of *text*, every value a string, or None when it is not a mapping."""
    match = _FRONTMATTER.match(text)
    if match is None:
        return {}
    block = match.group(0).strip().removeprefix("---").removesuffix("---")
    try:
        header = yaml.load(block, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return None
    if header is None:
        return {}
    return header if isinstance(header, dict) else None


def _header_problems(name: str, header: dict[str, Any], body: str) -> list[str]:
    if name in _COMPUTED.split():
        return ["has the name of a text OSPREY computes from settings; rename the file"]
    if name in _FACTS or name in _PARTS.split():
        extra = sorted(set(header) - {_BASED_ON})
        if not extra:
            return []
        only = "replaces OSPREY's text of that name, so its frontmatter may state only `based_on`"
        if name in _FACTS and _BASED_ON not in header:
            return [f"{only}; replace the frontmatter with `based_on: {_FACTS[name]}`"]
        return [f"{only}; remove {_quoted(extra)}, or rename the file to add a text of your own"]
    unknown = sorted(set(header) - set(_OWN_KEYS))
    if unknown:
        return [
            f"has frontmatter the build refuses; remove {_quoted(unknown)} (it may state only "
            f"{_quoted(_OWN_KEYS)})"
        ]
    wrong = _wrong_values(header, body)
    return [f"has frontmatter the build refuses; {'; '.join(wrong)}"] if wrong else []


def _wrong_values(header: dict[str, Any], body: str) -> list[str]:
    """What to correct in the frontmatter of a text of the deployment's own."""
    wrong: list[str] = []
    audience, read = header.get("audience", "everyone"), header.get("read", "always")
    if audience not in _AUDIENCES:
        wrong.append("set `audience` to `everyone` or `main`, or remove it")
    if read not in _READS:
        wrong.append("set `read` to `always` or `on-demand`, or remove it")
    elif read == "on-demand" and audience != "main":
        wrong.append("`read: on-demand` needs `audience: main`")
    description = header.get("description")
    if description and not isinstance(description, str):
        wrong.append("write `description` as one line of text")
    elif not (description or _first_line(body)).strip():
        wrong.append("add a `description` of one line, as the text has no words to take it from")
    logins = header.get("logins")
    if logins is not None and not (
        isinstance(logins, list) and logins and all(isinstance(x, str) and x for x in logins)
    ):
        wrong.append("write `logins` as a list of login names, or remove it")
    return wrong


def _first_line(body: str) -> str:
    lines = (line.strip().lstrip("#").strip() for line in body.splitlines())
    return next((line for line in lines if line), "")


def _quoted(keys: Iterable[str]) -> str:
    return ", ".join(f"`{key}`" for key in keys)


def _refused(rel: str) -> str | None:
    """Why ``agent/rules/`` does not take a file at *rel* below it, or None when it does."""
    path = PurePosixPath(rel)
    if path.suffix != ".md":
        return "is not a Markdown file"
    return "is in a subdirectory" if len(path.parts) > 1 else None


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


def _recorded(render: Path) -> dict[str, Any]:
    """The ownership entries the render's manifest records."""
    try:
        manifest = json.loads((render / _MANIFEST).read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        return {}
    recorded = manifest.get("user_owned") if isinstance(manifest, dict) else None
    return recorded if isinstance(recorded, dict) else {}


def _claims(render: Path, config: dict[Any, Any]) -> list[str]:
    """Every ownership entry of the render, from its configuration and from its manifest."""
    listed = (config.get("scaffold") or {}).get("user_owned") or ()
    return [name for name in (*listed, *_recorded(render)) if isinstance(name, str)]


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
