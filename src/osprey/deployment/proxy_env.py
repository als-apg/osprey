"""The site proxy a deployment declares, handed to every container it starts.

A site that reaches the outside world only through a proxy says so once, in the
env chain: ``HTTP_PROXY``, ``HTTPS_PROXY`` and ``NO_PROXY`` in ``.env.shared``
(or ``.env``). Every compose invocation OSPREY runs then carries one more
override (:func:`compose_proxy_override`) that sets those names in the
``environment:`` of every service the invocation's files define, so no service
has to name them again and no template has to spell them.

The rules are the ones a container needs to actually use the proxy:

* **Only the uppercase names are read.** They are the chain's spelling.
* **Both spellings are written.** Clients disagree about which case they read
  (CPython's ``getproxies_environment`` reads both and lets the lowercase one
  win; curl reads the lowercase one alone), so each setting is written under
  its uppercase name and its lowercase twin, both interpolated from the
  uppercase name so the two cannot disagree.
* **Only a setting with a value is written.** An explicit empty entry would
  turn the proxy off for that scheme and override whatever the container
  runtime injects itself, so a name that resolves to nothing is written under
  neither spelling. A deployment that declares no proxy gets no override.
  ``NO_PROXY`` is the exception once any of the three holds a value: it is
  then always written, because OSPREY adds to it (below).
* **Values stay references.** The override spells ``${NAME:-}``; compose
  interpolates it from the same ``--env-file`` chain and process environment
  every other reference is resolved from, so no proxy URL is written to disk.

The override is an explicit ``environment:`` entry, which outranks an
``env_file:`` and whatever the runtime copies in from the host. That matters
under rootless podman, which hands a container the invoking shell's proxy
variables unless the container sets them itself: without the override a service
that does not read the chain runs on the login shell's proxy settings instead of
the deployment's.

``NO_PROXY`` is the one setting OSPREY adds to. Every container honours the
proxy, so every call one container makes to another has to be on the bypass
list, and OSPREY is what knows those names. Each container is handed the
deployment's own ``NO_PROXY`` followed by ``localhost``, ``127.0.0.1`` and
every name a service of the render answers to on the compose network: its
service key, its ``container_name`` and its network aliases
(:func:`service_network_names`). The deployment's list keeps what only the
site knows: internal hosts, domains and subnets.

The names come from the whole render, not from the files of one invocation, so
starting a single service writes the same value as starting the stack. A name
the deployment's list already holds is not repeated. The deployment's part
stays a reference; the added names are literals, and no separator is written
beside an empty reference.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import yaml

from osprey_connectors.dotenv import merge_chain

#: The proxy settings every container of a deployment is handed, in the
#: spelling the deploy env chain carries them under. Each one that has a value
#: reaches every container under this name and under its lowercase twin, both
#: interpolated from this name; one with no value reaches none under either
#: spelling.
PROXY_ENV_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")

#: The addresses of a container's own loopback, which never go through a proxy.
LOOPBACK_NAMES = ("localhost", "127.0.0.1")

#: The top-level extension key the labels override records the render's
#: network names under. Compose ignores a top-level ``x-`` key.
NETWORK_NAMES_KEY = "x-osprey-network-names"

_OVERRIDE_HEADER = """\
# osprey-proxy.*.override.yml — written for one compose invocation. Do not edit.
#
# The site proxy the env chain declares (HTTP_PROXY, HTTPS_PROXY, NO_PROXY), for
# every service of the invocation, under both spellings. Values are references:
# compose interpolates them from the chain. NO_PROXY is followed by the names
# the deployment's own services answer to, which containers reach directly.
"""


def proxy_env_names_with_a_value(
    root: Path | str, environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """The members of :data:`PROXY_ENV_NAMES` compose will interpolate to a value.

    Read where compose reads them, in its order: the process environment
    first, then the merged env chain. A name that resolves to nothing there
    is left out, so it is written under neither spelling.

    Args:
        root: The deployment repo root, which holds the env chain.
        environ: The environment to read; ``None`` reads the process's.

    Returns:
        The names with a non-blank value, in :data:`PROXY_ENV_NAMES` order.
    """
    environ = os.environ if environ is None else environ
    chain = merge_chain(Path(root))
    return tuple(name for name in PROXY_ENV_NAMES if environ.get(name, chain.get(name, "")).strip())


def service_network_names(services: Mapping) -> list[str]:
    """Every name the services of one compose document answer to on its networks.

    Args:
        services: A compose document's ``services:`` mapping.

    Returns:
        Per service, in document order: its key, its ``container_name`` and
        the aliases of each network it joins. No name twice.
    """
    names: list[str] = []
    for key, service in services.items():
        found = [str(key)]
        if isinstance(service, Mapping):
            if service.get("container_name"):
                found.append(str(service["container_name"]))
            networks = service.get("networks")
            if isinstance(networks, Mapping):
                for network in networks.values():
                    aliases = network.get("aliases") if isinstance(network, Mapping) else None
                    if isinstance(aliases, list):
                        found.extend(str(alias) for alias in aliases)
        names.extend(name for name in found if name not in names)
    return names


def no_proxy_value(base: str, network_names: Iterable[str] = ()) -> str:
    """What a container's ``NO_PROXY`` is set to.

    Args:
        base: The deployment's own ``NO_PROXY`` where compose reads it; blank
            when it sets none.
        network_names: The names the render's services answer to.

    Returns:
        A reference to the deployment's list, when it holds a value, followed
        by :data:`LOOPBACK_NAMES` and *network_names*, leaving out what that
        list already names. No leading, trailing or doubled comma.
    """
    listed = {entry.strip().lower() for entry in base.split(",")}
    added: list[str] = []
    for name in (*LOOPBACK_NAMES, *network_names):
        if name.lower() not in listed and name not in added:
            added.append(name)
    parts = (["${NO_PROXY:-}"] if base.strip() else []) + added
    return ",".join(parts)


def proxy_environment(
    names: Iterable[str], no_proxy: str = "", network_names: Iterable[str] = ()
) -> dict[str, str]:
    """The ``environment:`` entries that hand the site proxy to one container.

    Args:
        names: Members of :data:`PROXY_ENV_NAMES` that hold a value.
        no_proxy: The deployment's own ``NO_PROXY`` value; blank when none.
        network_names: The names the render's services answer to.

    Returns:
        Each name and its lowercase twin, in :data:`PROXY_ENV_NAMES` order,
        both set to a compose reference to the uppercase name. ``NO_PROXY`` is
        always among them when any name holds a value, and carries
        :func:`no_proxy_value`. Empty when no name holds a value.
    """
    held = set(names)
    if not held:
        return {}
    entries: dict[str, str] = {}
    for name in PROXY_ENV_NAMES:
        if name == "NO_PROXY":
            value = no_proxy_value(no_proxy if name in held else "", network_names)
        elif name in held:
            value = f"${{{name}:-}}"
        else:
            continue
        entries[name] = value
        entries[name.lower()] = value
    return entries


def compose_proxy_override(
    root: Path | str,
    compose_files: Sequence[str | Path],
    environ: Mapping[str, str] | None = None,
    network_names: Iterable[str] = (),
) -> dict | None:
    """The proxy entries for every service *compose_files* define.

    Args:
        root: The deployment repo root, absolute; relative files resolve
            against it, and it holds the env chain.
        compose_files: The invocation's compose files.
        environ: The environment to read; ``None`` reads the process's.
        network_names: The names the services of the WHOLE render answer to,
            which every container reaches directly.

    Returns:
        An override document, or ``None`` when no proxy setting holds a value
        or the files define no service.
    """
    from osprey.deployment.compose_merge import ComposeMergeError, _load_compose_document

    root = Path(root)
    environ = os.environ if environ is None else environ
    held = proxy_env_names_with_a_value(root, environ)
    no_proxy = environ.get("NO_PROXY", merge_chain(root).get("NO_PROXY", ""))
    entries = proxy_environment(held, no_proxy, network_names)
    if not entries:
        return None
    services: dict[str, dict] = {}
    for compose_file in compose_files:
        path = Path(compose_file)
        try:
            document = _load_compose_document(path if path.is_absolute() else root / path)
        except ComposeMergeError:
            # Compose reports the file on its own terms.
            continue
        defined = document.get("services")
        if not isinstance(defined, Mapping):
            continue
        for name in defined:
            services.setdefault(str(name), {"environment": dict(entries)})
    return {"services": services} if services else None


def write_proxy_override(directory: Path, document: Mapping) -> Path:
    """Write *document* as a proxy override in *directory*, named by its content.

    Content-addressed, so two concurrent invocations over different service
    sets never write the same path.

    Args:
        directory: The render zone (``<repo>/build``).
        document: What :func:`compose_proxy_override` returned.

    Returns:
        The written file, for one more ``-f``.
    """
    from osprey.deployment.compose_merge import _FILE_MODE
    from osprey_connectors.safety_file import atomic_replace

    text = _OVERRIDE_HEADER + "\n" + yaml.safe_dump(dict(document), sort_keys=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    target = directory / f"osprey-proxy.{digest}.override.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(target, text.encode("utf-8"), mode=_FILE_MODE, sync="best_effort")
    return target
