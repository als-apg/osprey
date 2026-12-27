"""Every key of a login file that the deployment decides for every login.

A key counts however it is spelled. The retired keys of earlier entries,
``control_system.type`` and ``writes_enabled``, are theirs to name.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

#: What the deployment decides: each key and everything below it.
_DEPLOYMENT = (
    "agent_data",
    "agent_record",
    "api.jev",
    "application.registry_path",
    "archiver",
    "ariel",
    "artifact_server",
    "bluesky",
    "build_dir",
    "channel_directory",
    "channel_finder",
    "claude_code.cli_version",
    "cli",
    "code_review.enabled",
    "code_review.level",
    "code_review.modes",
    "code_review.prompt",
    "code_review.time_limit",
    "compose_up_timeout",
    "container_runtime",
    "control_system",
    "deploy",
    "deployed_services",
    "deployment.host_identity",
    "deployment.port_base",
    "dispatch",
    "execution",
    "facility_graph.basis",
    "facility_graph.claims",
    "facility_knowledge",
    "file_paths",
    "health.auto",
    "health.categories",
    "health.disk",
    "health.interval_s",
    "health.on_demand_timeout_s",
    "health.plugins",
    "health.suite_timeout_s",
    "health.title",
    "health.web",
    "hooks",
    "images.base_registry",
    "images.pip_extra_index_url",
    "images.pip_index_url",
    "images.pip_no_proxy",
    "images.platform",
    "images.playwright_download_host",
    "images.registry",
    "images.site_ca",
    "images.skip_browser",
    "images.tag",
    "logbook",
    "modules",
    "offline",
    "prebuilt_images",
    "project_name",
    "project_root",
    "provenance",
    "python_executor",
    "registry",
    "registry_path",
    "services",
    "simulation",
    "system",
    "watchdogs",
    "web_terminal_ready_timeout",
)
#: What a login decides inside those: each key and everything below it.
_LOGIN = (
    "control_system.limits_checking",
    "control_system.login_tiers",
    "control_system.target_switch.start",
    "control_system.write_tools",
    "control_system.writes",
    "simulation.models",
)
_TYPE_KEY = "control_system.type"
_RETIRED_LEAF = "writes_enabled"
_LAYER_DIR = "tiers"
_LAYER_SUFFIX = ".yml"
_MERGE_TAG = "tag:yaml.org,2002:merge"

#: The first segment of each key the deployment decides.
_SECTIONS = frozenset(key.partition(".")[0] for key in _DEPLOYMENT)
#: A key in a file that does not parse.
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_SPELLED_KEY = re.compile(r"""(?:^|[\s{,])["']?([A-Za-z_][\w.-]*)["']?\s*:""")


def remaining(root: Path) -> list[str]:
    directory = root / _LAYER_DIR
    if not directory.is_dir():
        return []
    left: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.suffix == _LAYER_SUFFIX and not path.name.startswith(".") and path.is_file():
            text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
            left.extend(_places(text, path.relative_to(root).as_posix()))
    return left


def _places(text: str, rel: str) -> list[str]:
    try:
        tree = _tree(text, ("config", "*"))
    except (yaml.YAMLError, ValueError, OverflowError) as fault:
        if not _seems_to_set_one(text):
            return []
        return [
            f"`{rel}` {_why(fault)} and seems to set a key the deployment decides: repair "
            "it, then run the upgrade again."
        ]
    return [
        f"`{rel}` line {key.start_mark.line + 1} sets `{dotted}`, which the deployment decides "
        "for every login: set it in `profile.yml` if it should hold there, and delete it here."
        for name, config in _pairs(tree)
        if name.value == "config"
        for key, dotted in _leaves(config)
        if _deployment_decides(dotted)
    ]


def _seems_to_set_one(text: str) -> bool:
    """Whether a file that does not parse spells such a key, or opens a section holding one."""
    code = _COMMENT.sub(r"\1", text)
    return any(_deployment_decides(key) or key in _SECTIONS for key in _SPELLED_KEY.findall(code))


def _leaves(
    node: yaml.Node, prefix: tuple[str, ...] = (), inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, str]]:
    """The key and dotted path of every value below *node*; an empty mapping states none.

    Nor does a mapping that holds itself, one of those *inside* names by id.
    """
    if id(node) in inside:
        return
    for key, value in _pairs(node):
        path = (*prefix, key.value)
        if isinstance(value, yaml.MappingNode):
            yield from _leaves(value, path, (*inside, id(node)))
        else:
            yield key, ".".join(path)


def _deployment_decides(dotted: str) -> bool:
    if dotted == _TYPE_KEY or dotted.rpartition(".")[2] == _RETIRED_LEAF:
        return False
    return _below(dotted, _DEPLOYMENT) and not _below(dotted, _LOGIN)


def _below(dotted: str, keys: tuple[str, ...]) -> bool:
    return any(dotted == key or dotted.startswith(f"{key}.") for key in keys)


class _Listed(yaml.YAMLError):
    """A list stands where a document has a block."""


def _tree(text: str, *targets: tuple[str, ...]) -> yaml.Node | None:
    """The nodes of *text*; raises when it does not parse, or a list hides one of *targets*."""
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    if any(_lists_a_block(tree, target) for target in targets):
        raise _Listed("holds a list where a block belongs")
    return tree


def _why(fault: Exception) -> str:
    return str(fault) if isinstance(fault, _Listed) else "is not valid YAML"


def _lists_a_block(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> bool:
    """Whether a list stands in place of a block of *node* on the way to *target*."""
    if isinstance(node, yaml.SequenceNode):
        return bool(node.value)
    below = [((*prefix, *key.value.split(".")), value) for key, value in _pairs(node)]
    return any(
        _lists_a_block(value, target, path)
        for path, value in below
        if len(path) < len(target) and target[: len(path)] == path
    )


def _pairs(
    node: yaml.Node | None, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The key and value nodes of a mapping, those a ``<<`` merges in included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        if key.tag == _MERGE_TAG:
            for source in value.value if isinstance(value, yaml.SequenceNode) else (value,):
                yield from _pairs(source, (*inside, id(node)))
        else:
            yield key, value
