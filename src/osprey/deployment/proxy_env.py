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
* **Values stay references.** The override spells ``${NAME:-}``; compose
  interpolates it from the same ``--env-file`` chain and process environment
  every other reference is resolved from, so no proxy URL is written to disk.

The override is an explicit ``environment:`` entry, which outranks an
``env_file:`` and whatever the runtime copies in from the host. That matters
under rootless podman, which hands a container the invoking shell's proxy
variables unless the container sets them itself: without the override a service
that does not read the chain runs on the login shell's proxy settings instead of
the deployment's.

``NO_PROXY`` is handed through as the deployment wrote it. Every container now
honours it, so it has to list what containers reach directly: ``localhost``,
``127.0.0.1``, and the names the deployment's own services answer to on the
compose network.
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

_OVERRIDE_HEADER = """\
# osprey-proxy.*.override.yml — written for one compose invocation. Do not edit.
#
# The site proxy the env chain declares (HTTP_PROXY, HTTPS_PROXY, NO_PROXY), for
# every service of the invocation, under both spellings. Values are references:
# compose interpolates them from the chain.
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


def proxy_environment(names: Iterable[str]) -> dict[str, str]:
    """The ``environment:`` entries that hand *names* to one container.

    Args:
        names: Members of :data:`PROXY_ENV_NAMES` that hold a value.

    Returns:
        Each name and its lowercase twin, in :data:`PROXY_ENV_NAMES` order,
        both set to a compose reference to the uppercase name.
    """
    held = set(names)
    entries: dict[str, str] = {}
    for name in PROXY_ENV_NAMES:
        if name in held:
            reference = f"${{{name}:-}}"
            entries[name] = reference
            entries[name.lower()] = reference
    return entries


def compose_proxy_override(
    root: Path | str,
    compose_files: Sequence[str | Path],
    environ: Mapping[str, str] | None = None,
) -> dict | None:
    """The proxy entries for every service *compose_files* define.

    Args:
        root: The deployment repo root, absolute; relative files resolve
            against it, and it holds the env chain.
        compose_files: The invocation's compose files.
        environ: The environment to read; ``None`` reads the process's.

    Returns:
        An override document, or ``None`` when no proxy setting holds a value
        or the files define no service.
    """
    from osprey.deployment.compose_merge import ComposeMergeError, _load_compose_document

    root = Path(root)
    entries = proxy_environment(proxy_env_names_with_a_value(root, environ))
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
