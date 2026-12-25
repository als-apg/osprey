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
_SPELLED_KEY = re.compile(r"""(?:^|[\s{,])["']?([A-Za-z_][\w.-]*)["']?\s*:""")


def remaining(root: Path) -> list[str]:
    directory = root / _LAYER_DIR
    if not directory.is_dir():
        return []
    left: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.suffix == _LAYER_SUFFIX and not path.name.startswith(".") and path.is_file():
            text = path.read_bytes().decode("utf-8", errors="replace")
            left.extend(_places(text, path.relative_to(root).as_posix()))
    return left


def _places(text: str, rel: str) -> list[str]:
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        if not _seems_to_set_one(text):
            return []
        return [
            f"`{rel}` is not valid YAML and seems to set a key the deployment decides: repair "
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
    code = "\n".join(line.partition("#")[0] for line in text.splitlines())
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
