"""Simple container runtime detection for Docker and Podman.

Detects available container runtime and provides command helpers.
The oldest supported runtimes are the ones :data:`RUNTIME_FLOORS` names.

Examples:
    Basic usage::

        from osprey.deployment.runtime_helper import get_runtime_command

        cmd = get_runtime_command(config)
        # Returns: ['docker', 'compose'] or ['podman', 'compose']

    From a shell, the runtime ``osprey up`` would drive::

        RUNTIME="$(python -m osprey.deployment.runtime_helper --build)" || exit 1

    It prints ``docker`` or ``podman`` and nothing else on stdout. It reads
    ``CONTAINER_RUNTIME`` and auto-detects when that is unset; ``--build`` also
    refuses a host that cannot build OSPREY's images. A refusal prints the
    reason on stderr and exits non-zero.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from osprey_connectors.logger import configure_logging, get_logger

logger = get_logger("deployment.runtime")

#: How long a runtime probe may go unanswered before OSPREY says it is still
#: waiting. A runtime normally answers in well under a second; past this the
#: operator is told what the verb is waiting on instead of watching a silent step.
_RUNTIME_ANSWER_NOTICE_S = 5

#: The hang guard. A runtime that answers at all (a Docker Desktop VM resuming, a
#: host under heavy load) answers inside it; it exists only so a wedged runtime
#: cannot hold a verb forever, and reaching it is reported as "did not answer",
#: never as a verdict on whether the runtime runs.
_RUNTIME_ANSWER_CEILING_S = 120

#: Memoized detections, keyed on the runtimes a call would probe — which folds in
#: both ``CONTAINER_RUNTIME`` and the config's ``container_runtime``. Keying on
#: those inputs rather than memoizing a single answer per process keeps a
#: config-less call from pinning the runtime for a later call that names one.
_runtime_cmd_cache: dict[tuple[str, ...], list[str]] = {}

#: Memoized compose provider probes, keyed on the compose argv base that was
#: probed (``("podman", "compose")`` and friends). Keyed the same way as
#: ``_runtime_cmd_cache`` so a probe of one runtime never answers for another,
#: and cleared by the same :func:`reset_runtime_cache` test hook.
_compose_provider_cache: dict[tuple[str, ...], "ComposeProviderInfo"] = {}


def _runtimes_to_try(config: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Ordered runtimes to probe, from the ``CONTAINER_RUNTIME`` env var then config.

    An explicit ``docker``/``podman`` from either source (env wins) pins the list
    to that one runtime; anything else — including ``auto``, an absent key, and a
    config-less call — falls back to trying docker then podman.
    """
    selected = config.get("container_runtime", "auto") if config else None

    env_runtime = os.getenv("CONTAINER_RUNTIME")
    if env_runtime:
        selected = env_runtime

    if selected and selected.lower() in ("docker", "podman"):
        return (selected.lower(),)
    return ("docker", "podman")


#: ``podman version 4.9.4`` at the start of a line: what ``docker --version``
#: answers when ``docker`` is podman's Docker-CLI emulation rather than Docker.
_PODMAN_VERSION_BANNER = re.compile(r"^podman version\b", re.IGNORECASE | re.MULTILINE)

#: The notice the emulation prints on stderr before every command it forwards,
#: unless the host has created ``/etc/containers/nodocker`` to quiet it.
_PODMAN_EMULATION_NOTICE = "emulate docker cli using podman"


def _docker_is_podman_emulation() -> bool:
    """Whether ``docker`` on this host is podman's Docker-CLI emulation.

    The ``podman-docker`` package (standard on RHEL) installs a ``docker``
    that forwards every command to podman. It answers both runtime probes,
    because podman answers them, so the probes alone would resolve it to a
    ``docker compose`` argv that podman then hands to its own compose provider:
    every docker-only flag reaches a provider that may reject it, and every
    podman-only rule is skipped for a deployment that runs on podman.

    Asked with ``docker --version``, which needs no daemon. A probe that cannot
    run or does not answer reads as "not the emulation", leaving the verdict on
    the runtime to the probes that follow it.
    """
    try:
        result = _await_runtime_answer(["docker", "--version"], text=True)
    except (subprocess.TimeoutExpired, OSError):
        return False
    answer = f"{result.stdout or ''}\n{result.stderr or ''}"
    return bool(_PODMAN_VERSION_BANNER.search(answer)) or (
        _PODMAN_EMULATION_NOTICE in answer.lower()
    )


#: The refusal for a pinned ``docker`` that is podman's emulation. A pin is the
#: operator's explicit choice, so it is never re-pointed at podman behind their
#: back; the setting that matches the host is named instead. The pin may also be
#: one an earlier ``osprey build`` recorded while answering ``auto``, before
#: ``auto`` knew the emulation, so the rebuild that re-answers it is named too.
_PINNED_DOCKER_IS_PODMAN = (
    "container_runtime is docker, but `docker` on this host is podman's Docker-CLI "
    "emulation (the podman-docker package): every container it starts runs under "
    "podman. If the profile says `auto`, run `osprey build` again; it records podman "
    "now. If docker was set on purpose, set `container_runtime: podman` instead, or "
    "export CONTAINER_RUNTIME=podman."
)


def _await_runtime_answer(
    argv: Sequence[str], *, text: bool = False
) -> subprocess.CompletedProcess[Any]:
    """Run a runtime probe and wait for its answer, announcing a long wait.

    Runs ``argv`` with ``capture_output=True``, ``text=text`` and
    ``timeout=_RUNTIME_ANSWER_CEILING_S``. If no answer has come after
    ``_RUNTIME_ANSWER_NOTICE_S``, a warning says what the call is still waiting
    on. The notice timer is cancelled and joined before this returns, so no
    notice prints after the answer and no timer thread outlives the call.

    Args:
        argv: The runtime command to run, e.g. ``["docker", "ps"]``.
        text: Decode the captured streams as text.

    Returns:
        The completed process, whatever its exit code.

    Raises:
        subprocess.TimeoutExpired: The runtime did not answer within the hang
            guard; ``subprocess.run`` has killed the child.
        OSError: The command could not be started.
    """
    shown = " ".join(str(part) for part in argv)
    notice = threading.Timer(
        _RUNTIME_ANSWER_NOTICE_S,
        logger.warning,
        args=(
            "Still waiting for `%s` to answer (gives up after %ss).",
            shown,
            _RUNTIME_ANSWER_CEILING_S,
        ),
    )
    notice.name = "runtime-answer-notice"
    notice.daemon = True
    notice.start()
    try:
        return subprocess.run(
            list(argv), capture_output=True, text=text, timeout=_RUNTIME_ANSWER_CEILING_S
        )
    finally:
        notice.cancel()
        notice.join()


def _no_answer(argv: Sequence[object], timeout: float) -> str:
    """The clause a message gives for a runtime command that reached the hang guard."""
    return f"`{' '.join(str(part) for part in argv)}` did not answer within {timeout:g}s"


def _retry_hint(runtime: str) -> str:
    """What to do about a runtime that did not answer."""
    return f"Run `{runtime} ps` to see whether it answers, then retry."


class _ProbeOutcome(StrEnum):
    """How a runtime probe failed."""

    EXITED = "exited"  #: The runtime answered with a non-zero exit.
    NO_ANSWER = "no-answer"  #: The hang guard was reached.
    NOT_EXECUTABLE = "not-executable"  #: The binary could not be started.


@dataclass(frozen=True)
class _ProbeFailure:
    """Why a runtime cannot serve a compose invocation.

    Attributes:
        outcome: How the probe failed.
        reason: One clause naming the probe and what it did, worded for the
            fall-through warning and the refusal.
    """

    outcome: _ProbeOutcome
    reason: str


def _probe_runtime(runtime: str) -> _ProbeFailure | None:
    """Why ``runtime`` cannot serve a compose invocation, or ``None`` when it can.

    Two probes: ``<runtime> compose version`` (a compose implementation is
    reachable through it) and ``<runtime> ps`` (its daemon answers — a docker
    CLI with no daemon behind it passes the first and fails the second). The
    verdict is the runtime's own answer; the only clock is the hang guard, and
    reaching it is reported as no answer, never as a stopped runtime.
    """
    try:
        version = _await_runtime_answer([runtime, "compose", "version"])
        if version.returncode != 0:
            return _ProbeFailure(
                _ProbeOutcome.EXITED,
                f"`{runtime} compose version` exited {version.returncode}",
            )
        ps = _await_runtime_answer([runtime, "ps"])
        if ps.returncode != 0:
            return _ProbeFailure(_ProbeOutcome.EXITED, f"`{runtime} ps` exited {ps.returncode}")
        return None
    except subprocess.TimeoutExpired as e:
        return _ProbeFailure(_ProbeOutcome.NO_ANSWER, _no_answer(e.cmd, e.timeout))
    except FileNotFoundError:
        return _ProbeFailure(
            _ProbeOutcome.NOT_EXECUTABLE, f"`{runtime}` is on PATH but could not be executed"
        )


def _no_usable_runtime_message(skipped: Sequence[tuple[str, _ProbeFailure]]) -> str:
    """The refusal for installed runtimes that were probed and could not serve.

    Names only the runtimes that were probed, in probe order, each with what
    its probe did. The "not running" help attaches only to a runtime that
    answered with a non-zero exit.
    """
    outcomes = {failure.outcome for _, failure in skipped}
    if outcomes == {_ProbeOutcome.EXITED}:
        header = "Container runtime installed but not running:"
    elif outcomes == {_ProbeOutcome.NO_ANSWER}:
        header = "Container runtime installed but did not answer:"
    else:
        header = "No installed container runtime is usable:"

    blocks = [header]
    for runtime, failure in skipped:
        if failure.outcome is _ProbeOutcome.EXITED:
            help_text = (
                _get_docker_not_running_message()
                if runtime == "docker"
                else _get_podman_not_running_message()
            )
            blocks.append(f"{failure.reason}.\n\n{help_text}")
        else:
            blocks.append(f"{failure.reason}. {_retry_hint(runtime)}")
    return "\n\n".join(blocks)


def get_runtime_command(config: Mapping[str, Any] | None = None) -> list[str]:
    """Get container compose command.

    Checks CONTAINER_RUNTIME env var, then config.container_runtime,
    auto-detects if 'auto' or not set. The detection is memoized per resolved
    runtime preference, so callers passing different configs (or none) each get
    the runtime their own inputs select.

    A ``docker`` that is podman's Docker-CLI emulation is never served as
    docker: ``auto`` passes over it to podman, which is what it runs on, and a
    pin to ``docker`` is refused with the setting that matches the host.

    Args:
        config: Optional configuration mapping

    Returns:
        Command list: ['docker', 'compose'] or ['podman', 'compose']

    Raises:
        RuntimeError: If no container runtime with compose support found, or
            ``docker`` is pinned and is podman's emulation.
    """
    candidates = _runtimes_to_try(config)

    cached = _runtime_cmd_cache.get(candidates)
    if cached is not None:
        return cached.copy()

    # Try each runtime. An INSTALLED runtime that fails its probe is skipped,
    # but never quietly: the skip is recorded and, if a later candidate is
    # selected, warned with the probe that failed. Falling from docker to
    # podman on one slow `docker ps` is a decision the operator has to be able
    # to see — a lifecycle verb served by the other runtime cannot see the
    # containers it was asked about, and reports a running stack as stopped.
    skipped: list[tuple[str, _ProbeFailure]] = []
    for runtime in candidates:
        if not shutil.which(runtime):
            continue

        if runtime == "docker" and _docker_is_podman_emulation():
            if candidates == ("docker",):
                raise RuntimeError(_PINNED_DOCKER_IS_PODMAN)
            logger.info(
                "container_runtime: auto passed over `docker`: on this host it is podman's "
                "Docker-CLI emulation, so the deployment is driven as podman."
            )
            continue

        failure = _probe_runtime(runtime)
        if failure is not None:
            skipped.append((runtime, failure))
            continue

        cmd = [runtime, "compose"]
        _runtime_cmd_cache[candidates] = cmd
        for other, failure in skipped:
            logger.warning(
                "container_runtime: auto chose %s after skipping %s — %s is installed but %s. "
                "Containers running under %s are not visible from %s; if this deployment's "
                "are, start %s and retry with CONTAINER_RUNTIME=%s.",
                runtime,
                other,
                other,
                failure.reason,
                other,
                runtime,
                other,
                other,
            )
        return cmd.copy()

    # A runtime was probed and could not serve: say what each probe did, and
    # name no runtime this call did not probe.
    if skipped:
        raise RuntimeError(_no_usable_runtime_message(skipped))

    # Nothing was probed - check if any are installed but not running
    docker_installed = shutil.which("docker") is not None
    podman_installed = shutil.which("podman") is not None

    if docker_installed or podman_installed:
        # Runtimes are installed but not running
        error_parts = ["Container runtime installed but not running:\n"]
        if docker_installed:
            error_parts.append("\n" + _get_docker_not_running_message())
        if podman_installed:
            error_parts.append("\n" + _get_podman_not_running_message())
        raise RuntimeError("".join(error_parts))
    # No runtime installed at all
    raise RuntimeError(
        "No container runtime found. Install "
        f"{_floor(RuntimeProduct.DOCKER_ENGINE)} or newer "
        f"({_floor(RuntimeProduct.DOCKER_DESKTOP)} or newer on macOS/Windows) "
        f"or {_floor(RuntimeProduct.PODMAN)} or newer\n"
        "Docker: https://docs.docker.com/get-docker/\n"
        "Podman: https://podman.io/getting-started/installation"
    )


def no_container_runtime_installed() -> bool:
    """Whether neither container runtime is on this host's PATH.

    The narrower half of the failure :func:`get_runtime_command` raises: "no
    runtime is installed" and "a runtime is installed but is not answering" both
    leave a caller without a runtime, but only the first can be a deliberate
    state — a deployment that runs no containers has no use for one. Exposed as
    a predicate so a caller distinguishes them by asking rather than by matching
    on the message text.

    Returns:
        ``True`` when neither ``docker`` nor ``podman`` resolves on ``PATH``.
    """
    return shutil.which("docker") is None and shutil.which("podman") is None


#: Memoized answers of :func:`runtime_is_rootless`, keyed on the runtime asked.
#: Cleared by :func:`reset_runtime_cache` like the other probes.
_rootless_cache: dict[str, bool] = {}


def runtime_is_rootless(config: Mapping[str, Any] | None = None) -> bool:
    """Whether the deployment's containers run under rootless podman.

    Rootless podman runs each container in a user namespace that maps the
    deploy user's own uid and gid to 0 and every other container id into the
    user's subordinate range. A host gid therefore names a different group
    inside the container, or none, which is what a caller that hands host ids
    to the runtime has to know.

    Asked of podman only (``podman info``), once per process. Docker is not
    asked and reads as not rootless. A runtime that cannot be resolved or does
    not answer also reads as not rootless: the caller keeps the behaviour it
    has on a rootful host, and the runtime's own failure is reported by the
    command that needs the runtime.

    Args:
        config: Optional configuration mapping, as for :func:`get_runtime_command`.

    Returns:
        ``True`` only when podman reports that it runs rootless.
    """
    try:
        runtime = get_runtime_command(config)[0]
    except RuntimeError:
        return False
    if runtime != "podman":
        return False
    cached = _rootless_cache.get(runtime)
    if cached is not None:
        return cached
    argv = [runtime, "info", "--format", "{{.Host.Security.Rootless}}"]
    try:
        result = _await_runtime_answer(argv, text=True)
    except (subprocess.TimeoutExpired, OSError):
        return False
    if result.returncode != 0:
        return False
    rootless = (result.stdout or "").strip().lower() == "true"
    _rootless_cache[runtime] = rootless
    return rootless


def reset_runtime_cache() -> None:
    """Clear every memoized runtime command so the next call re-detects.

    Primarily used for test isolation: a test that fakes the docker/podman
    probe pins the detected runtime for the rest of the process otherwise.
    """
    _runtime_cmd_cache.clear()
    _compose_provider_cache.clear()
    _rootless_cache.clear()


class ComposeProvider(StrEnum):
    """Which compose implementation actually runs behind a compose argv base.

    The runtime binary does not answer this: ``podman compose`` is a dispatcher
    that hands the work to whichever external provider the host has configured,
    so a ``podman`` argv can be served by podman-compose *or* by Docker Compose
    v2. The two providers need different invocation shapes, so callers branch on
    this rather than on ``cmd[0]``.
    """

    DOCKER_V2 = "docker-compose-v2"
    PODMAN_COMPOSE = "podman-compose"


class RuntimeProduct(StrEnum):
    """A container runtime or compose provider OSPREY states a floor for."""

    DOCKER_ENGINE = "Docker Engine"
    DOCKER_DESKTOP = "Docker Desktop"
    PODMAN = "Podman"
    PODMAN_COMPOSE = "podman-compose"


#: The oldest version of each runtime product OSPREY supports.
RUNTIME_FLOORS: Mapping[RuntimeProduct, tuple[int, ...]] = MappingProxyType(
    {
        # The builtin BuildKit frontend of Engine 20.10 is what every shipped
        # recipe is held to: it builds ``RUN --mount`` without a syntax directive.
        RuntimeProduct.DOCKER_ENGINE: (20, 10),
        # Desktop 4.0 ships Engine 20.10.
        RuntimeProduct.DOCKER_DESKTOP: (4, 0),
        # Podman 4.1 vendors the first buildah that accepts ``sharing=`` on a
        # cache mount, which the shipped recipes use.
        RuntimeProduct.PODMAN: (4, 1),
        # What EPEL 8 ships stock (EPEL 9 ships 1.5.0), so facilities on
        # distribution packages are covered without building anything from
        # source; OSPREY's compose invocation is compatible with it.
        RuntimeProduct.PODMAN_COMPOSE: (1, 0, 6),
    }
)

#: ``podman-compose version 1.0.6``, however it is embedded in the surrounding
#: dispatcher chatter. Requires the literal hyphenated name, so the docker
#: pattern below cannot match it.
_PODMAN_COMPOSE_BANNER = re.compile(
    r"podman-compose\s+version:?\s+v?(\d+(?:\.\d+)*)", re.IGNORECASE
)

#: ``Docker Compose version v2.24.5``. The space between the two words is
#: load-bearing: Compose v1 announced itself as ``docker-compose version 1.29.2``
#: and is not a supported provider, so it must fall through to the fail-closed
#: branch rather than being read as a v2.
_DOCKER_COMPOSE_BANNER = re.compile(
    r"docker\s+compose\s+version:?\s+v?(\d+(?:\.\d+)*)", re.IGNORECASE
)


@dataclass(frozen=True)
class ComposeProviderInfo:
    """The provider behind a compose argv base, with the version it reported.

    Attributes:
        provider: Which supported implementation answered the probe.
        version: Parsed version as an int tuple, directly comparable
            (``info.version >= RUNTIME_FLOORS[RuntimeProduct.PODMAN_COMPOSE]``).
        version_text: The version exactly as the provider printed it.
        banner: The trimmed stdout+stderr of the probe, kept for diagnostics.
    """

    provider: ComposeProvider
    version: tuple[int, ...]
    version_text: str
    banner: str


class UnsupportedComposeProviderError(RuntimeError):
    """Raised when the compose provider is not one OSPREY can invoke correctly.

    A ``RuntimeError`` subclass so the existing "no usable runtime" handling in
    this module and its callers keeps catching it.
    """


def _format_version(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _floor(product: RuntimeProduct) -> str:
    """``<product> <floor>``, e.g. ``Podman 4.1``."""
    return f"{product} {_format_version(RUNTIME_FLOORS[product])}"


def _parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _unsupported_provider_message(base: Sequence[str], detail: str, banner: str) -> str:
    """Fail-closed text: what was wrong, what is supported, what was reported."""
    lines = [
        f"Unsupported compose provider behind `{' '.join(base)}`: {detail}",
        "",
        "OSPREY supports Docker Compose v2 and "
        f"{_floor(RuntimeProduct.PODMAN_COMPOSE)} or newer. See the container "
        "runtime compatibility statement in the deployment guide "
        "(https://als-apg.github.io/osprey/how-to/deploy-project/index.html) for the "
        "supported providers and the "
        "invocation shape each one gets.",
    ]
    if banner:
        lines.extend(["", "The provider reported:", textwrap.indent(banner, "  ")])
    return "\n".join(lines)


def detect_compose_provider(
    cmd: Sequence[str] | None = None,
    config: Mapping[str, Any] | None = None,
) -> ComposeProviderInfo:
    """Probe which compose implementation serves a compose argv base.

    Runs ``<base> version`` and reads the banner from stdout *and* stderr —
    ``podman compose`` prints its "executing external compose provider" notice
    on stderr and the provider's own banner on stdout, and which stream carries
    what varies by version, so both are scanned as one text.

    Recognition is by banner, never by ``cmd[0]``: a host whose podman is
    configured to delegate to Docker Compose v2 reports the Docker banner and is
    reported as :attr:`ComposeProvider.DOCKER_V2`, because the invocation shape
    follows the provider that parses the argv, not the binary that forwards it.

    Anything else fails closed rather than guessing: an unrecognized banner, a
    podman-compose older than its :data:`RUNTIME_FLOORS` entry, a Compose v1,
    or a probe that could not be run at all or did not answer within the hang
    guard. Guessing would mean emitting an
    argv the provider silently mis-parses, which surfaces much later as a
    deploy that came up against the wrong files.

    Memoized per argv base and cleared by :func:`reset_runtime_cache`. Only
    successful probes are cached, so a fail-closed run is re-probed after the
    host is fixed rather than staying poisoned for the process.

    Args:
        cmd: Compose argv base to probe, e.g. ``["podman", "compose"]``.
            Defaults to :func:`get_runtime_command`'s answer for ``config``.
        config: Optional configuration mapping, used only when ``cmd`` is
            omitted.

    Returns:
        The detected provider and its version.

    Raises:
        UnsupportedComposeProviderError: The provider is not supported, its
            version is below the floor, or the probe could not be run.
    """
    base = list(cmd) if cmd is not None else get_runtime_command(config)
    key = tuple(base)

    cached = _compose_provider_cache.get(key)
    if cached is not None:
        return cached

    try:
        result = _await_runtime_answer([*base, "version"], text=True)
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedComposeProviderError(
            _unsupported_provider_message(base, _no_answer([*base, "version"], exc.timeout), "")
        ) from exc
    except OSError as exc:
        raise UnsupportedComposeProviderError(
            _unsupported_provider_message(base, f"the version probe could not run ({exc})", "")
        ) from exc

    banner = "\n".join(
        stream.strip() for stream in (result.stdout or "", result.stderr or "") if stream.strip()
    )

    podman_match = _PODMAN_COMPOSE_BANNER.search(banner)
    if podman_match:
        version = _parse_version(podman_match.group(1))
        if version < RUNTIME_FLOORS[RuntimeProduct.PODMAN_COMPOSE]:
            raise UnsupportedComposeProviderError(
                _unsupported_provider_message(
                    base,
                    f"podman-compose {podman_match.group(1)} is older than the supported "
                    f"floor {_format_version(RUNTIME_FLOORS[RuntimeProduct.PODMAN_COMPOSE])}",
                    banner,
                )
            )
        info = ComposeProviderInfo(
            provider=ComposeProvider.PODMAN_COMPOSE,
            version=version,
            version_text=podman_match.group(1),
            banner=banner,
        )
        _compose_provider_cache[key] = info
        return info

    docker_match = _DOCKER_COMPOSE_BANNER.search(banner)
    if docker_match:
        version = _parse_version(docker_match.group(1))
        if version < (2,):
            raise UnsupportedComposeProviderError(
                _unsupported_provider_message(
                    base,
                    f"Docker Compose {docker_match.group(1)} predates Compose v2",
                    banner,
                )
            )
        info = ComposeProviderInfo(
            provider=ComposeProvider.DOCKER_V2,
            version=version,
            version_text=docker_match.group(1),
            banner=banner,
        )
        _compose_provider_cache[key] = info
        return info

    if "podman-compose" in banner.lower():
        # The dispatcher named podman-compose but no version came back, so the
        # floor cannot be checked — the one thing that must not be assumed.
        raise UnsupportedComposeProviderError(
            _unsupported_provider_message(
                base, "podman-compose reported no parseable version", banner
            )
        )

    detail = "the version banner was not recognized"
    if result.returncode != 0:
        detail += f" (probe exited {result.returncode})"
    raise UnsupportedComposeProviderError(_unsupported_provider_message(base, detail, banner))


#: Environment variable carrying :func:`env_chain_digest`'s answer into a
#: compose invocation. The rendered templates interpolate it into an
#: ``osprey.env.digest`` container label, so the name is part of the compose
#: contract and is spelled here once for every producer and consumer of it.
ENV_DIGEST_VAR = "OSPREY_ENV_DIGEST"

#: The same contract as :data:`ENV_DIGEST_VAR`, for the other file a container
#: reads its settings out of: the rendered config the build decided on. Carried
#: into the ``osprey.config.digest`` label the generated labels override gives
#: every rendered service.
CONFIG_DIGEST_VAR = "OSPREY_CONFIG_DIGEST"


def env_chain_digest(repo_root: Path | str) -> str:
    """Fingerprint of the env chain's *contents* under ``repo_root``.

    THE recipe, spelled once so every reproducer agrees on it:

    * take :func:`osprey_connectors.dotenv.chain_files` for ``repo_root`` — the
      existing members of ``.env.shared``, ``.env``, in that order;
    * feed each file's raw bytes, unparsed and in that order, into one
      ``sha256``; the files are concatenated into a single hash, not hashed
      individually;
    * return the hex digest — or the **empty string** when the chain has no
      existing member at all, which is a valid project shape rather than an
      error.

    Nothing else is mixed in: not the file names, not their modification times,
    not ``repo_root``. Two deployments whose chain files hold identical bytes
    have identical digests, and a comment-only edit changes the digest just as a
    value edit does. Parsing instead of hashing raw bytes would be a second,
    subtly different answer to "did the env change?", so the bytes are hashed as
    they sit on disk.

    Membership is not encoded, deliberately: moving a key from ``.env.shared``
    into ``.env`` byte-for-byte leaves the digest unchanged. Chain-set drift is
    a build-time question, answered by the ``osprey up`` preflight, not by this
    content fingerprint.

    :param repo_root: Directory the chain lives in (the deployment repo root).
    :return: Hex sha256 of the concatenated chain, or ``""`` for an empty chain.
    """
    from osprey_connectors.dotenv import chain_files

    paths = chain_files(Path(repo_root))
    if not paths:
        return ""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def as_built_config_digest(repo_root: Path | str) -> str:
    """Fingerprint of the *contents* of the config this repo's build decided on.

    :func:`env_chain_digest`'s twin, for the other file whose contents reach a
    container without passing through the compose document. Every service
    directory receives the rendered project configuration as its own
    ``config.yml`` and mounts it, so ``osprey set`` changes a FILE — and compose
    decides whether to recreate a container by comparing service definitions,
    which such a change leaves identical. Without a label carrying this, the
    container keeps serving the configuration it parsed at startup, and ``set``
    -> ``build`` -> ``up`` reports success having changed nothing an operator
    can observe.

    Hashes ``<repo_root>/build/config.yml`` — the single as-built config
    (:func:`osprey.deployment.container_lifecycle.as_built_config_path`), which
    is what ``up`` starts from and what every per-service copy is rendered from.
    One file rather than the copies: they are one document, and hashing the
    source keeps this answer independent of how many services a deployment has.

    Raw bytes, like the env chain, and for the same reason — parsing would be a
    second, subtly different answer to "did the config change?". A **comment**
    edit therefore moves the digest and recreates containers. That is the honest
    trade: the alternative is a semantic diff that has to stay in step with
    every reader of the file, and a spurious recreate costs a restart while a
    missed one leaves a container lying about its own configuration.

    :param repo_root: The deployment repo root (the compose project directory).
    :return: Hex sha256 of the as-built config, or ``""`` when the repo has no
        rendered build yet — a valid state for every verb that runs before one.
    """
    from osprey.deployment.container_lifecycle import as_built_config_path

    path = as_built_config_path(repo_root)
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_env(
    config: dict | None,
    base_env: dict[str, str] | None = None,
    *,
    ignore_orphans: bool = False,
    project: str | None = None,
) -> dict[str, str]:
    """Build the environment for a runtime (docker/podman compose) invocation.

    Pins ``COMPOSE_PROJECT_NAME`` to :func:`compose_generator.resolve_project_name`
    so the volume namespace compose derives (``<COMPOSE_PROJECT_NAME>_<name>``)
    always matches the project name baked into container labels. Left unset,
    compose falls back to ``basename(cwd)`` for the volume namespace, which can
    silently diverge from the label project name (e.g. an explicit
    ``project_name`` in config, or a deploy invoked from a different cwd than
    ``project_root``). Every subprocess/exec call that shells out to a runtime
    command should build its env through this function rather than passing
    ``os.environ`` (or a copy of it) directly.

    Also injects :data:`ENV_DIGEST_VAR` (:func:`env_chain_digest` of the repo
    the invocation is pinned to), and injects it unconditionally rather than
    on request. The rendered templates carry an ``osprey.env.digest`` label
    interpolated from it, and a label is compose's own recreate trigger: podman-
    compose does not diff a container's environment against the env files it was
    built from, so an edit to ``.env`` reaches a *running* container only if
    something in the compose document itself changed. Folding the chain's
    content hash into a label makes that edit a document change, so the affected
    containers are recreated on both providers.

    Unconditional is the point. The value only works as a recreate trigger if
    every invocation that can reach ``up`` computes the SAME one — a single call
    site that skipped it would interpolate the label to the empty string, look
    like a document change to compose, and recreate the whole stack for no
    reason. That is also why the digest is not a caller's argument: it is
    derived here, from the same repo root compose is pinned to, for all of them.

    ``ignore_orphans=True`` additionally sets ``COMPOSE_IGNORE_ORPHANS``, and
    is for the web-terminal call sites only. There it is structural, not
    cosmetic: a web-terminal deploy runs TWO compose invocations against the
    single project this function pins — the backend services under
    ``build/services/*.yml`` and the web stack under
    ``docker-compose.web.yml`` — so each one necessarily sees the other's
    containers as orphans of the shared project, and says so at length, twice
    per deploy. The warning's own suggested remedy (``--remove-orphans``) is
    the one thing that must never be run there: it would delete the other
    stack, which is exactly why both call sites in
    :mod:`~osprey.deployment.web_terminals.provision` forbid the flag. A
    warning whose only advertised fix is destructive, in a situation the
    design guarantees, is pure noise — so it is turned off at the source
    rather than left for every operator to learn to ignore.

    It must stay opt-in because the single-stack paths are the mirror image:
    plain ``osprey up`` reconciles with ``up --remove-orphans`` and ``clean``
    tears down with ``down --remove-orphans``, and docker compose hard-errors
    on the combination ("cannot combine COMPOSE_IGNORE_ORPHANS and
    --remove-orphans") rather than letting one win. A default-on env var
    would turn every one of those deploys into that error.

    Args:
        config: Configuration dictionary used to resolve the project name.
            Falsy values (``None``, ``{}``) resolve the same as an empty dict,
            i.e. the ``"unnamed-project"`` fallback.
        base_env: Environment to layer the pin onto. Defaults to
            ``os.environ``. Never mutated — a fresh copy is always returned.
        ignore_orphans: Set ``COMPOSE_IGNORE_ORPHANS=1`` for a compose
            invocation that shares its project with another one by design.
            Never combine with a ``--remove-orphans`` argv.
        project: The compose project to pin instead of the one ``config``
            resolves. An observer passes the project the last start recorded;
            a start leaves it unset and decides through ``config``.

    Returns:
        A new environment dict with ``COMPOSE_PROJECT_NAME``,
        :data:`ENV_DIGEST_VAR`, :data:`CONFIG_DIGEST_VAR` and every
        ``OSPREY_AGENT_RECORD_DIGEST_*`` variable of
        :func:`~osprey.agent_record.credentials.digest_env` set, and
        ``OSPREY_DISPATCH_WORKER_ENV_DIGEST`` for a deployment with dispatch
        workers (and
        ``COMPOSE_IGNORE_ORPHANS`` when requested).
    """
    from osprey.deployment.compose_generator import resolve_project_name, resolve_repo_root

    env = dict(base_env if base_env is not None else os.environ)
    env["COMPOSE_PROJECT_NAME"] = project or resolve_project_name(config or {})
    # Derived from the repo compose_base_cmd pins as --project-directory, so the
    # digest covers the same chain files compose itself resolves ./.env* against.
    repo_root = resolve_repo_root(config)
    env[ENV_DIGEST_VAR] = env_chain_digest(repo_root)
    # Unconditional for the same reason the env digest is: the value only works
    # as a recreate trigger if every invocation that can reach `up` computes the
    # same one, and a call site that skipped it would interpolate the label to
    # empty, read as a document change, and recreate the whole stack for nothing.
    env[CONFIG_DIGEST_VAR] = as_built_config_digest(repo_root)
    # And the same again for the credential files: one variable per service
    # that is handed any, each interpolated into that service's
    # `osprey.agent-record.cred.digest` label, so a credential minted anew
    # recreates its owners and nothing else. Never raises either.
    from osprey.agent_record.credentials import digest_env

    env.update(digest_env(repo_root, config))
    # The dispatch bus's key files, the same way: one digest per container that
    # reads one, so a key file that changed recreates its owner. Empty off the bus.
    from osprey.deployment.dispatch_bus_keys import digest_env as bus_digest_env

    env.update(bus_digest_env(repo_root, config))
    # The dispatch workers' generated env file, the same way: its digest is the
    # workers' `osprey.dispatch-worker.env.digest` label, so a regenerated file
    # recreates them. Empty without dispatch workers.
    from osprey.deployment.dispatch_worker_env import digest_env as worker_env_digest_env

    env.update(worker_env_digest_env(repo_root, config))
    if ignore_orphans:
        env["COMPOSE_IGNORE_ORPHANS"] = "1"
    return env


def with_plain_progress(cmd: list[str], *, provider: ComposeProvider | None) -> list[str]:
    """Add ``--progress plain`` to a docker compose argv so it cannot garble.

    Takes an already-resolved compose argv rather than resolving one itself,
    deliberately: every call site reaches its runtime through the
    ``get_runtime_command`` name bound in *its own* module, which is the seam
    the deploy tests monkeypatch. A helper that called ``get_runtime_command``
    internally would resolve this module's binding instead, walk straight past
    that patch, and run live runtime detection inside unit tests.

    Compose's default (``auto``) selects a TTY renderer on an interactive
    terminal, which repaints each frame by moving the cursor up N lines and
    rewriting them — without erasing to end of line. Long project and service names
    (``osprey-demo-bluesky-queueserver`` and friends) wrap on a
    normal-width terminal, the renderer's N is then wrong by the number of
    wrapped lines, and successive frames overprint each other into
    unreadable fragments. ``plain`` is append-only, so it has no frame
    arithmetic to get wrong.

    Docker Compose v2 behind the docker CLI only, deliberately, and both halves
    are checked. ``--progress`` is a Docker Compose v2 flag, so the provider
    that parses the argv has to be that one; ``podman compose`` delegates to
    whichever provider the host has, and a provider that rejects an unknown
    flag would turn a cosmetic improvement into a failed deploy. Podman hosts
    keep compose's own default, and lose little: ``auto`` already resolves to
    ``plain`` whenever stdout is not a terminal, which covers CI and systemd —
    the places a production deploy's output is actually captured.

    ``--progress`` is a global flag, valid ahead of every compose subcommand,
    so callers append their ``-f``/``--env-file`` arguments and the subcommand
    afterwards unchanged.

    Args:
        cmd: A compose argv base, e.g. ``["docker", "compose"]``, as returned
            by :func:`get_runtime_command`. Extended in place and returned, so
            ``with_plain_progress(get_runtime_command(config), provider=...)``
            reads as one expression at the call site.
        provider: The compose provider :func:`detect_compose_provider` found
            behind ``cmd``. ``None`` (not probed) adds nothing.

    Returns:
        The same list, with the flag appended when docker's CLI hands it to
        Docker Compose v2.
    """
    if cmd and cmd[0] == "docker" and provider is ComposeProvider.DOCKER_V2:
        cmd.extend(("--progress", "plain"))
    return cmd


def verify_runtime_is_running(
    config: Mapping[str, Any] | None = None, *, runtime: str | None = None
) -> tuple[bool, str]:
    """Verify that the detected container runtime is actually running.

    Args:
        config: Optional configuration mapping
        runtime: The runtime to check instead of the one ``config`` decides;
            an observer passes the runtime the last start recorded.

    Returns:
        Tuple of (is_running: bool, error_message: str)
        If running: (True, "")
        If not running: (False, helpful error message)
        If ``<runtime> ps`` does not answer within the hang guard: (False, a
        message saying it did not answer, never that the runtime is not running)
    """
    try:
        binary = runtime if runtime is not None else get_runtime_command(config)[0]

        # Try a simple ps command to verify daemon is accessible
        result = _await_runtime_answer([binary, "ps"], text=True)

        if result.returncode == 0:
            return True, ""

        # Check for common error patterns
        stderr = result.stderr.lower()

        if "cannot connect to the docker daemon" in stderr or "docker daemon" in stderr:
            return False, _get_docker_not_running_message()

        if "cannot connect to podman" in stderr or "connection refused" in stderr:
            return False, _get_podman_not_running_message()

        # Generic error
        return False, f"`{binary} ps` exited {result.returncode}:\n{result.stderr}"

    except subprocess.TimeoutExpired as exc:
        return False, f"{_no_answer([binary, 'ps'], exc.timeout)}. {_retry_hint(binary)}"
    except RuntimeError as e:
        # No runtime found at all
        return False, str(e)
    except Exception as e:
        return False, f"Error checking container runtime: {e}"


def _get_docker_not_running_message() -> str:
    """Get platform-specific message for Docker not running."""
    import platform

    system = platform.system()

    if system == "Darwin":  # macOS
        return (
            "Docker Desktop is not running.\n\n"
            "To fix this:\n"
            "1. Open Docker Desktop from Applications\n"
            "2. Wait for Docker to start (whale icon in menu bar should be steady)\n"
            "3. Try your command again\n\n"
            "If Docker Desktop is not installed:\n"
            "https://docs.docker.com/desktop/install/mac-install/"
        )
    if system == "Windows":
        return (
            "Docker Desktop is not running.\n\n"
            "To fix this:\n"
            "1. Start Docker Desktop from the Start menu\n"
            "2. Wait for Docker to start (system tray icon should be running)\n"
            "3. Try your command again\n\n"
            "If Docker Desktop is not installed:\n"
            "https://docs.docker.com/desktop/install/windows-install/"
        )
    # Linux
    return (
        "Docker daemon is not running.\n\n"
        "To fix this:\n"
        "1. Start Docker: sudo systemctl start docker\n"
        "2. Enable on boot: sudo systemctl enable docker\n"
        "3. Check status: sudo systemctl status docker\n\n"
        "If permission issues, add user to docker group:\n"
        "sudo usermod -aG docker $USER\n"
        "(then log out and back in)"
    )


def _get_podman_not_running_message() -> str:
    """Get platform-specific message for Podman not running."""
    import platform

    system = platform.system()

    if system in ["Darwin", "Windows"]:  # macOS or Windows
        return (
            "Podman machine is not running.\n\n"
            "To fix this:\n"
            "1. Start Podman: podman machine start\n"
            "2. Check status: podman machine list\n\n"
            "If no machine exists:\n"
            "1. Initialize: podman machine init\n"
            "2. Start: podman machine start"
        )
    # Linux
    return (
        "Podman service is not responding.\n\n"
        "To fix this:\n"
        "1. Check status: systemctl --user status podman.socket\n"
        "2. Start if needed: systemctl --user start podman.socket\n\n"
        "For rootful Podman:\n"
        "sudo systemctl start podman.socket"
    )


def get_ps_command(
    config: Mapping[str, Any] | None = None,
    all_containers: bool = False,
    *,
    runtime: str | None = None,
) -> list[str]:
    """Get container ps command.

    Args:
        config: Optional configuration mapping
        all_containers: Include stopped containers (-a flag)
        runtime: The runtime to run instead of the one ``config`` decides;
            an observer passes the runtime the last start recorded.

    Returns:
        Command list for ps operation with JSON format
    """
    if runtime is None:
        runtime = get_runtime_command(config)[0]

    ps_cmd = [runtime, "ps"]
    if all_containers:
        ps_cmd.append("-a")
    ps_cmd.extend(["--format", "json"])

    return ps_cmd


def runtime_reports_absent(stderr: str) -> bool:
    """Whether a failed removal failed only because there was nothing there.

    Matched on the runtime's own wording because neither docker nor podman
    distinguishes "already gone" from "would not go" by exit code. Kept
    deliberately narrow: anything else is surfaced to the operator. Every
    exact-named removal in :mod:`osprey.deployment` classifies its failures
    through :func:`removal_refusal`, which asks this.
    """
    lowered = stderr.lower()
    return "no such" in lowered or "not found" in lowered


def removal_refusal(result: subprocess.CompletedProcess) -> str | None:
    """Why the runtime refused an exact-named removal, or ``None`` if nothing is left.

    Exit 0 and a failure whose stderr says the resource was not there
    (:func:`runtime_reports_absent`) both mean the resource is gone. Anything
    else returns the runtime's stderr, or ``exit N`` when it printed nothing,
    for the caller to collect.
    """
    if result.returncode == 0:
        return None
    stderr = (result.stderr or "").strip()
    if runtime_reports_absent(stderr):
        logger.debug("Already gone: %s", " ".join(map(str, result.args)))
        return None
    return stderr or f"exit {result.returncode}"


def _inspect_image_id(cmd: list[str], env: dict[str, str] | None) -> str | None:
    """Run an inspect ``cmd`` that prints one image ID; normalize or return None.

    A non-zero exit (missing image/container) or empty output yields ``None`` so
    callers can treat an absent target as "nothing to reconcile" rather than
    raising. The ``sha256:`` prefix is stripped so IDs from an image inspect and
    a container inspect compare equal regardless of which form the runtime emits.
    """
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        return None
    image_id = result.stdout.strip()
    if not image_id:
        return None
    return image_id.removeprefix("sha256:")


def get_image_id(runtime: str, image: str, env: dict[str, str] | None = None) -> str | None:
    """Image ID a local image reference currently resolves to, or ``None``.

    Runs ``<runtime> image inspect --format {{.Id}} <image>``. A reference not
    present locally (e.g. a tag that was never pulled) returns ``None`` instead
    of raising, so a caller reconciling image drift can skip it.
    """
    return _inspect_image_id([runtime, "image", "inspect", "--format", "{{.Id}}", image], env)


def get_container_image_id(
    runtime: str, container: str, env: dict[str, str] | None = None
) -> str | None:
    """Image ID a container was created from, or ``None`` if it doesn't exist.

    Runs ``<runtime> container inspect --format {{.Image}} <container>``. A
    missing container returns ``None`` (a no-op for the caller), so reconciling
    a service whose container hasn't been created yet is harmless.
    """
    return _inspect_image_id(
        [runtime, "container", "inspect", "--format", "{{.Image}}", container], env
    )


# ---------------------------------------------------------------------------
# podman + Docker Compose v2: the empty-credential registry refusal
#
# `podman compose` is a dispatcher, and one of the providers it will dispatch
# to is the Docker Compose v2 CLI plugin. detect_compose_provider reports that
# host as DOCKER_V2 and OSPREY invokes it correctly -- the argv shape is not the
# problem. Image BUILDS are: a `FROM` that has to fetch its base image reaches
# the registry with an empty credential instead of with none at all, and the
# registry answers 401. The same host pulls the same image fine through `podman
# pull` and through `podman compose pull`; only the build path carries the
# empty credential, which is why this cannot be fixed with `podman login`.
#
# An anonymous pull would have worked. Supplying ""/"" is strictly worse than
# supplying nothing, and it is what converts a working public pull into a
# refusal whose wording ("incorrect username or password") points at a password
# nobody typed.


#: Substrings that together identify the empty-credential refusal. All must be
#: present: the 401 wording alone is also what a genuinely wrong `podman login`
#: produces, and mistaking that for this bug would send an operator to change a
#: provider when they should fix their password. Requiring the pull-time frame
#: ("fetching manifest") pins it to the build path this actually affects.
_REGISTRY_AUTH_DENIED_MARKERS: tuple[str, ...] = (
    "fetching manifest",
    "unable to retrieve auth token",
    "incorrect username or password",
)


#: What to do about it. Both entries are real escapes, in the order a facility
#: would prefer them: podman-compose is the provider OSPREY's own CI pins for
#: the podman lane, and docker is the other supported runtime outright.
_REGISTRY_AUTH_REMEDY = (
    "podman handed the registry an EMPTY credential for this pull, and the registry "
    "rejected it -- the wording names a password, but none was ever sent. This is the "
    "podman-with-Docker-Compose-v2 provider pairing, not a wrong login: `podman login` "
    "does not fix it, because the credential does not come from podman's auth file.\n"
    "Either:\n"
    "  - install podman-compose and pin it as podman's provider, in containers.conf:\n"
    "\n"
    "        [engine]\n"
    '        compose_providers = ["/absolute/path/to/podman-compose"]\n'
    "\n"
    "  - or run this deployment on docker (start the Docker daemon, or set\n"
    "    container_runtime: docker), which uses its own compose provider.\n"
    "\n"
    "Pre-pulling the base images (`podman pull <image>`) also unblocks a single run: "
    "a build that needs no fetch never presents the credential."
)


def diagnose_build_failure(output: str) -> str | None:
    """Explain a failed build's output, or ``None`` when there is nothing to add.

    Reads a captured build log (or any fragment of one) and recognizes the
    empty-credential registry refusal described above, which otherwise reaches
    the operator as a 401 about a password they never entered.

    Substring matching rather than a parse: the text arrives wrapped in the
    dispatcher's own chatter, in whichever line-ending and ANSI decoration the
    provider emitted, and every one of those variants is the same failure.

    Deliberately conservative. It answers only the signature it can name, so a
    build that failed for any other reason -- a missing wheel, a compile error,
    an unreachable private registry -- passes through untouched rather than
    collecting a confident and wrong remedy.

    :param output: Captured build output, whole or partial.
    :returns: Operator-facing remedy text, or ``None`` for no opinion.
    """
    if not output:
        return None
    if all(marker in output for marker in _REGISTRY_AUTH_DENIED_MARKERS):
        return _REGISTRY_AUTH_REMEDY
    return None


# ---------------------------------------------------------------------------
# compose up on an unhealthy container: what the container itself said
#
# `compose up` waits on every `depends_on: condition: service_healthy` edge,
# and when a dependency's healthcheck never passes it aborts with one line --
# "dependency failed to start: container <name> is unhealthy" -- that names
# the container and nothing about why. The reason is in that container's own
# log, which the compose log does not carry, so the operator is sent to a
# spool that cannot answer the question.

#: The line compose ends on. Docker Compose v2 and podman-compose both spell
#: it this way; the name is whatever the runtime called the container.
_UNHEALTHY_CONTAINER_RE = re.compile(r"container (\S+) is unhealthy")

#: How much of an unhealthy container's log the failure report carries. A
#: startup refusal is a traceback plus its own message, and thirty lines holds
#: one whole; more would push the line that names the failure off the screen.
UNHEALTHY_LOG_TAIL_LINES = 30


def unhealthy_containers_in(output: str) -> list[str]:
    """The containers a compose failure blamed as unhealthy, in order, once each.

    :param output: Captured compose output, whole or partial.
    :returns: Container names as the runtime spelled them; empty when the
        output carries no such line.
    """
    names: list[str] = []
    for match in _UNHEALTHY_CONTAINER_RE.finditer(output or ""):
        name = match.group(1).rstrip(".,;:")
        if name not in names:
            names.append(name)
    return names


def container_log_tail(
    runtime: str, container: str, *, lines: int = UNHEALTHY_LOG_TAIL_LINES
) -> str | None:
    """The last ``lines`` of a container's log, both streams merged; ``None`` if unreadable.

    Advisory by contract: a runtime that will not answer, a container that is
    already gone, or a log that is empty all yield ``None`` rather than a second
    failure inside the report of the first.

    :param runtime: The container runtime binary (``docker`` or ``podman``).
    :param container: The container's name as the runtime reports it.
    :param lines: How many trailing lines to return.
    """
    try:
        result = subprocess.run(
            [runtime, "logs", "--tail", str(lines), container],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    text = (result.stdout or "").strip()
    return text or None


def explain_unhealthy_containers(output: str, runtime: str | None) -> str | None:
    """What each container compose blamed as unhealthy said before it was; ``None`` if none.

    One block per container: the name, then that container's last
    :data:`UNHEALTHY_LOG_TAIL_LINES` log lines indented beneath it, so the
    reason the healthcheck never passed is in the failure report instead of a
    ``logs`` invocation away. When the tail cannot be read -- no runtime to
    ask, a container already removed -- the block still names the container
    and the verb that shows its log.

    :param output: Captured compose output, whole or partial.
    :param runtime: The runtime binary to read logs with, or ``None`` when the
        caller could not resolve one.
    :returns: Operator-facing text, or ``None`` when nothing was blamed.
    """
    names = unhealthy_containers_in(output)
    if not names:
        return None
    blocks: list[str] = []
    for name in names:
        tail = container_log_tail(runtime, name) if runtime else None
        if tail is None:
            blocks.append(f"{name} is unhealthy. Run `osprey logs` to see why.")
            continue
        blocks.append(
            f"{name} is unhealthy. Its last {UNHEALTHY_LOG_TAIL_LINES} log lines:\n"
            + textwrap.indent(tail, "  ")
        )
    return "\n".join(blocks)


#: The one action that resolves the pairing, rendered in the CLI's remedy slot
#: rather than inside the advisory so it is not said twice.
PODMAN_COMPOSE_PROVIDER_REMEDY = (
    "install podman-compose and pin it in containers.conf "
    '([engine] compose_providers = ["/absolute/path/to/podman-compose"]), '
    "or deploy on docker"
)


def podman_compose_provider_advisory(runtime: str, provider: ComposeProvider) -> str | None:
    """Warn ahead of a build that this host's compose provider breaks base-image pulls.

    Fires only for podman served by Docker Compose v2 -- the pairing
    :func:`detect_compose_provider` reports as
    :attr:`ComposeProvider.DOCKER_V2` behind a ``podman`` argv. podman served by
    podman-compose is the configuration OSPREY's CI podman lane pins, and docker
    served by Docker Compose v2 is the ordinary docker case; both stay silent.

    A warning and not a refusal, on purpose. The pairing is one OSPREY declares
    supported and invokes correctly, and the break lands only on builds that
    must FETCH a base image -- a host whose images are already local, or which
    pulls from a registry that accepts the empty credential, completes normally.
    Refusing those would be causing an outage to describe one. What the operator
    needs before a long build is the name of the thing that is about to go
    wrong; :func:`diagnose_build_failure` says it again, in place, if it does.

    Takes the resolved runtime and provider rather than probing for them. The
    deploy has already paid for both by the time a preflight runs, and probing
    again from here would reach past the module-bound ``get_runtime_command``
    that the lifecycle tests patch -- shelling out for an answer the caller is
    holding. Being a pure function of the pairing also means it cannot fail, so
    unlike its sibling preflights it needs no totality contract of its own: the
    caller owns "the host could not be interrogated", which is where the two
    exceptions involved were already being reported.

    :param runtime: The resolved container runtime (``docker`` or ``podman``).
    :param provider: The compose provider detected behind it.
    :returns: Operator-facing advisory text, or ``None`` when the pairing is
        anything else.
    """
    if runtime != "podman" or provider is not ComposeProvider.DOCKER_V2:
        return None

    return (
        "`podman compose` on this host is served by Docker Compose v2, not by "
        "podman-compose. Image builds that must fetch a base image reach the registry "
        "with an empty credential on that pairing and are refused with a 401 naming a "
        "password that was never sent. Images already present locally are unaffected, "
        "so a build with nothing to fetch still succeeds."
    )


_GO_TRUE = frozenset({"1", "t", "T", "TRUE", "true", "True"})
_GO_FALSE = frozenset({"0", "f", "F", "FALSE", "false", "False"})


def _buildkit_switch(value: str | None) -> bool | None:
    """Read a ``DOCKER_BUILDKIT`` value exactly as Docker reads it.

    Docker parses the variable with Go's ``strconv.ParseBool`` and reads it only
    when it is set and not empty, so the words are Go's twelve and nothing else:
    no trimming, no other casing, no ``yes``/``on``.

    :param value: The variable's value as the environment holds it, or ``None``
        when it is not set.
    :returns: ``True`` or ``False`` for one of Go's boolean words, ``None`` when
        the variable is unset or empty.
    :raises ValueError: For any other value, which Docker refuses too; the
        message carries the value as given.
    """
    if value is None or value == "":
        return None
    if value in _GO_TRUE:
        return True
    if value in _GO_FALSE:
        return False
    raise ValueError(f"DOCKER_BUILDKIT expects a boolean value, got {value!r}")


def buildkit_missing(runtime: str, env: Mapping[str, str]) -> str | None:
    """Say what this host lacks to build OSPREY's images, if anything.

    OSPREY's Containerfiles use ``RUN --mount=type=cache`` and
    ``FROM --platform``, which only BuildKit honours; podman's builder honours
    both natively. Docker reaches BuildKit through the buildx CLI plugin:
    without it a build falls back to the legacy builder, which stops partway
    through on an error that names neither BuildKit nor the plugin.

    ``DOCKER_BUILDKIT`` is read first, exactly as Docker reads it (Go's boolean
    words; empty is unset), because it settles the question without asking the
    host: a false value forces the legacy builder whatever is installed, and a
    true value is the operator stating that this host builds with BuildKit --
    which a Compose release that links BuildKit in, rather than calling the
    plugin, does with no buildx present. A value Docker would refuse is refused
    here by its spelling.

    Total: a probe that cannot run or does not answer reports nothing. A host
    whose runtime is not answering is :func:`verify_runtime_is_running`'s to
    refuse, and it says so far better than a note about a plugin could.

    :param runtime: The resolved container runtime (``docker`` or ``podman``).
    :param env: The environment the build will run with.
    :returns: Operator-facing text naming the missing piece and its remedy, or
        ``None`` when the host can build.
    """
    if runtime != "docker":
        return None

    raw = env.get("DOCKER_BUILDKIT")
    try:
        switch = _buildkit_switch(raw)
    except ValueError:
        return (
            f"DOCKER_BUILDKIT={raw} is not a value Docker accepts: it takes only a boolean "
            "(1, t, T, TRUE, true, True / 0, f, F, FALSE, false, False) and refuses any "
            "other value. Set DOCKER_BUILDKIT to 1 or 0, or unset it, and run it again."
        )
    if switch is False:
        return (
            "OSPREY's images use BuildKit-only Containerfile features "
            f"(RUN --mount=type=cache, FROM --platform), and DOCKER_BUILDKIT={raw} forces "
            "Docker's legacy builder, which cannot build them. Unset DOCKER_BUILDKIT and "
            "run it again."
        )
    if switch is True:
        return None

    try:
        result = _await_runtime_answer([runtime, "buildx", "version"])
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode == 0:
        return None

    return (
        "OSPREY's images use BuildKit-only Containerfile features "
        "(RUN --mount=type=cache, FROM --platform), and this Docker has no buildx: "
        "`docker buildx version` fails, so the build would fall back to the legacy "
        "builder, which cannot build them.\n"
        "Install the docker-buildx plugin -- Docker Desktop ships it; on a Linux "
        "Docker Engine it is the docker-buildx-plugin package -- then run it again.\n"
        "If this host's Compose builds with BuildKit without the plugin, set "
        "DOCKER_BUILDKIT=1 to skip this check. podman needs nothing extra."
    )


# ---------------------------------------------------------------------------
# One-time transcripts copy
# ---------------------------------------------------------------------------

#: Environment variable holding a complete image reference that replaces the
#: transcripts copy's image, the catalogue's ``transcripts_copy`` entry
#: (:data:`~osprey.deployment.upstream_images.UPSTREAM_IMAGES`). That entry is
#: not the project image, because the copy runs before that image is built.
TRANSCRIPTS_COPY_IMAGE_ENV = "OSPREY_TRANSCRIPTS_COPY_IMAGE"

#: Copies the parent's transcripts directory, named by ``$1``, into ``/to``
#: with owners, modes and mtimes kept. A parent without that directory is
#: nothing to copy, not a failure.
_TRANSCRIPTS_COPY_SH = 'if [ -d "/from/$1" ]; then cp -a "/from/$1/." /to/; fi'

#: The labels compose stamps on a volume it creates, beside
#: :data:`~osprey.deployment.container_ownership.COMPOSE_PROJECT_LABEL`. Reset,
#: the orphan sweep and the feedback reader find a project's volumes by them.
_COMPOSE_VOLUME_LABEL = "com.docker.compose.volume"
_PODMAN_COMPOSE_PROJECT_LABEL = "io.podman.compose.project"


class TranscriptsCopyError(RuntimeError):
    """The transcripts copy could not be completed; ``up`` stops here."""


def transcripts_copy_image(env: Mapping[str, str] | None = None, base_registry: str = "") -> str:
    """The transcripts copy's image reference.

    ``OSPREY_TRANSCRIPTS_COPY_IMAGE`` in *env* (this process's environment when
    not given), when set and not blank, else the catalogue's ``transcripts_copy``
    entry on *base_registry*, the registry standing in for docker.io (``""`` for
    none).
    """
    from osprey.deployment.upstream_images import upstream_image

    source = os.environ if env is None else env
    override = (source.get(TRANSCRIPTS_COPY_IMAGE_ENV) or "").strip()
    return override or upstream_image("transcripts_copy", base_registry)


def copy_transcripts_once(
    config: Mapping[str, Any] | None,
    *,
    runtime: str | None = None,
    run: Any = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Give every transcripts volume its parent's existing transcripts, once.

    For each pair :func:`~osprey.deployment.compose_generator.claude_projects_volumes`
    names whose parent volume exists and whose transcripts volume does not: stop
    the containers mounting the pair, if they run, so nothing is written to the
    old directory after the copy (``up`` recreates them, because their mounts
    changed); create the transcripts volume with the labels compose would stamp
    on it; and copy the parent's transcripts directory into it in a one-shot
    root container. The old directory is left in place, shadowed by the mount.
    A pair whose transcripts volume exists is never copied again, and a parent
    without the directory gets an empty, labeled volume.

    Args:
        config: The deployment config.
        runtime: The runtime binary; resolved from *config* when not given.
        run: Stand-in for :func:`subprocess.run`, called as ``run(argv, env=...,
            capture_output=True, text=True)``.
        env: Environment for the runtime calls; defaults to this process's.

    Returns:
        The runtime names of the volumes this call created, in pair order.

    Raises:
        TranscriptsCopyError: When the image cannot be pulled, naming it, or a
            copy fails, naming the volume. A failed copy's volume is removed
            first, so the next ``up`` copies again.
    """
    from osprey.deployment.compose_generator import (
        claude_projects_volumes,
        resolve_base_registry,
        resolve_project_name,
    )
    from osprey.deployment.container_ownership import COMPOSE_PROJECT_LABEL

    config = dict(config or {})
    pairs = claude_projects_volumes(config)
    if not pairs:
        return []
    run = run or subprocess.run
    call_env = dict(env) if env is not None else None
    runtime = runtime or get_runtime_command(config)[0]
    project = resolve_project_name(config)
    podman = Path(runtime).name == "podman"

    def _call(argv: list[str]) -> subprocess.CompletedProcess:
        result: subprocess.CompletedProcess = run(
            argv, env=call_env, capture_output=True, text=True
        )
        return result

    def _volume_exists(name: str) -> bool:
        return _call([runtime, "volume", "inspect", name]).returncode == 0

    image: str | None = None
    created: list[str] = []
    for pair in pairs:
        parent = f"{project}_{pair['parent']}"
        target = f"{project}_{pair['volume']}"
        if not _volume_exists(parent) or _volume_exists(target):
            continue

        for container in pair["containers"]:
            state = _call([runtime, "container", "inspect", "-f", "{{.State.Running}}", container])
            if state.returncode == 0 and (state.stdout or "").strip() == "true":
                stopped = _call([runtime, "stop", container])
                if stopped.returncode != 0:
                    raise TranscriptsCopyError(
                        f"Could not stop {container} before copying its transcripts into "
                        f"{target}: {(stopped.stderr or '').strip()}"
                    )

        if image is None:
            image = transcripts_copy_image(env, resolve_base_registry(config))
            if _call([runtime, "image", "inspect", image]).returncode != 0:
                pulled = _call([runtime, "pull", image])
                if pulled.returncode != 0:
                    raise TranscriptsCopyError(
                        f"Could not pull {image}, which copies the existing transcripts into "
                        f"their own volumes: {(pulled.stderr or '').strip()}"
                    )

        labels = [
            f"{COMPOSE_PROJECT_LABEL}={project}",
            f"{_COMPOSE_VOLUME_LABEL}={pair['volume']}",
        ]
        if podman:
            labels.append(f"{_PODMAN_COMPOSE_PROJECT_LABEL}={project}")
        create = [runtime, "volume", "create"]
        for label in labels:
            create += ["--label", label]
        made = _call([*create, target])
        if made.returncode != 0:
            raise TranscriptsCopyError(
                f"Could not create the transcripts volume {target}: {(made.stderr or '').strip()}"
            )

        copied = _call(
            [
                runtime,
                "run",
                "--rm",
                "--user",
                "0:0",
                "--network",
                "none",
                "--mount",
                f"type=volume,source={parent},destination=/from,readonly",
                "--mount",
                f"type=volume,source={target},destination=/to",
                image,
                "sh",
                "-c",
                _TRANSCRIPTS_COPY_SH,
                "sh",
                pair["parent_dir"],
            ]
        )
        if copied.returncode != 0:
            _call([runtime, "volume", "rm", "-f", target])
            raise TranscriptsCopyError(
                f"Could not copy the transcripts of {parent} into {target}; the volume was "
                f"removed, so the next `osprey up` copies again: {(copied.stderr or '').strip()}"
            )
        logger.info("Copied the transcripts of %s into %s", parent, target)
        created.append(target)
    return created


class _UsageError(Exception):
    """An argument error, reported as one stderr line instead of argparse's usage block."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _UsageError(message)


def main(argv: list[str]) -> int:
    """Print the container runtime OSPREY drives on this host: ``[--build]``.

    Stdout carries exactly ``docker`` or ``podman`` and a newline, and the exit
    is 0. The decision is :func:`get_runtime_command`'s. With ``--build`` the
    host must also be able to build OSPREY's images (:func:`buildkit_missing`).
    A refusal leaves stdout empty, prints its reason on stderr and exits 1; an
    argument error exits 2. There is no ``--help``: an exit 0 must always carry
    a runtime.
    """
    configure_logging()
    parser = _Parser(prog="python -m osprey.deployment.runtime_helper", add_help=False)
    parser.add_argument("--build", action="store_true")
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        sys.stderr.write(f"usage: python -m osprey.deployment.runtime_helper [--build]: {exc}\n")
        return 2
    try:
        runtime = get_runtime_command(None)[0]
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    if args.build:
        refusal = buildkit_missing(runtime, os.environ)
        if refusal is not None:
            sys.stderr.write(f"{refusal}\n")
            return 1
    sys.stdout.write(f"{runtime}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
