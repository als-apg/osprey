"""The virtual accelerator's image: which image it is, and how it is built.

:class:`VAImageIdentity` is the one home of the VA image's tag and of the
build args its recipe is handed. The compose render reads it (the VA
fragment's ``image:`` line and ``args:`` block render from the identity the
render context carries), and so does any build that runs outside compose, so
the image a build produces and the image the VA serves are named and built
alike.

Two derivations share one constructor, :func:`va_image_identity_from_config`:

- the render's, from the deployment config the render holds, with the dev
  wheel and site build args of the build context it renders into;
- :func:`va_image_identity`, from a build profile before any render exists,
  with the overrides the build applies to the profile's ``config:`` block
  (the ``deploy:`` block's registry, tag and prebuilt switch) laid over it.

A build context staged by
:func:`osprey.deployment.compose_generator.stage_va_image_context` decides the
dev args: :func:`va_image_identity_for_context` adds ``OSPREY_DEV`` exactly
when that context holds a staged dev wheel.

A deployment that declares engine packages (``simulation/engines.yaml``) runs
its engines in that image, the one engine runtime.
:func:`ensure_engine_image` makes the image the build calls into available —
the override image, a pulled registry or prebuilt image whose recorded
declaration digest matches, or one built here under a tag of its own — reads
what it carries (:func:`read_inventory`) and refuses, as
:class:`~osprey.deployment.errors.EngineImageError`, an image that does not
answer the declaration. :func:`promote_engine_image` retags a built image to
the identity's tag once the build's render is in place. Every runtime argv is
the deployment's own runtime (docker or podman).

:func:`bind_declared_engines` is the one entry a command takes to reach the
declared engines: it reads the declaration, has the image (built, pulled or
named, or the one the last build recorded) and binds the engine route for the
block, so every engine lookup inside it reaches the image's engine host.
:func:`write_engine_record` writes ``engine-packages.json`` beside the
facility file of every render, naming the image the deployment serves.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from osprey.deployment.errors import EngineImageError

if TYPE_CHECKING:
    from osprey_connectors.simulation.engine_runtime import EngineInventory, EngineRoute
    from osprey_facility.engine_packages import EngineDeclaration
    from osprey_facility.roots import FacilityRoots

logger = logging.getLogger(__name__)

__all__ = [
    "ENGINE_IMAGE_CONTEXT",
    "ENGINE_RECORD_FILE",
    "FORCE_ENGINE_BUILD_ENV",
    "VA_IMAGE_KEY",
    "BoundEngines",
    "EngineImage",
    "EngineImageError",
    "VAImageIdentity",
    "bind_declared_engines",
    "build_va_image",
    "engine_route_for",
    "ensure_engine_image",
    "promote_engine_image",
    "read_inventory",
    "va_build_args",
    "va_image_identity",
    "va_image_identity_for_context",
    "va_image_identity_from_config",
    "write_engine_record",
]

#: The VA's key in :func:`~osprey.deployment.compose_generator.resolve_image_defaults`.
VA_IMAGE_KEY = "va"

#: The VA's ``services.<key>`` block, whose ``image`` names an override.
_VA_SERVICE_KEY = "virtual_accelerator"

#: The build args the identity sets itself, as opposed to the site's.
_OWN_ARGS = ("OSPREY_VERSION", "OSPREY_PROJECT_NAME", "OSPREY_DEV", "OSPREY_PIP_PRE")


@dataclass(frozen=True)
class VAImageIdentity:
    """Which image the virtual accelerator runs, and the args it is built with.

    :ivar tag: The full reference of the image OSPREY builds for the VA —
        ``<registry/><project>-va:<tag>`` off the image axes.
    :ivar registry: The registry that reference is named under, without a
        trailing ``/``; ``None`` for a host-local image.
    :ivar prebuilt: Whether the host must use images that are already present
        rather than build them (``OSPREY_PREBUILT_IMAGES``, then
        ``prebuilt_images``).
    :ivar override: The image ``services.virtual_accelerator.image`` names when
        it names one other than :attr:`tag`; the VA then runs that image and
        OSPREY builds none for it.
    :ivar build_args: ARG name -> value, in the order the compose fragment
        lists them: ``OSPREY_VERSION``, ``OSPREY_PROJECT_NAME``, the site's
        args sorted by name, then ``OSPREY_DEV`` and ``OSPREY_PIP_PRE`` when
        they apply.
    """

    tag: str
    registry: str | None
    prebuilt: bool
    override: str | None
    build_args: Mapping[str, str]

    @property
    def image(self) -> str:
        """The image the VA runs: the override when there is one, else :attr:`tag`."""
        return self.override or self.tag


def va_build_args(
    *,
    osprey_version: str,
    project_name: str,
    site_build_args: Mapping[str, str],
    dev_wheel_staged: bool,
) -> dict[str, str]:
    """The VA recipe's build args, in the order the compose fragment lists them.

    ``OSPREY_DEV`` is present only for a context that holds a staged dev
    wheel: it relaxes the recipe's pinned framework install, which only a
    wheel standing in for it makes safe. ``OSPREY_PIP_PRE`` follows the
    version, so a pre-release pin resolves its dependency layer with ``--pre``.

    :param osprey_version: The framework version the recipe pins.
    :param project_name: The deployment's project name.
    :param site_build_args: The site's build args for the context, the CA
        already rewritten to its in-context name.
    :param dev_wheel_staged: Whether the context holds a staged dev wheel.
    :return: ARG name -> value.
    """
    from osprey.version import is_prerelease

    args = {"OSPREY_VERSION": osprey_version, "OSPREY_PROJECT_NAME": project_name}
    args.update(sorted((str(k), str(v)) for k, v in site_build_args.items()))
    if dev_wheel_staged:
        args["OSPREY_DEV"] = "1"
    if is_prerelease(osprey_version):
        args["OSPREY_PIP_PRE"] = "1"
    return args


def va_image_identity_from_config(
    config: Mapping[str, Any],
    *,
    dev_wheel_staged: bool = False,
    site_build_args: Mapping[str, str] | None = None,
    osprey_version: str | None = None,
) -> VAImageIdentity:
    """The VA image identity of a deployment config.

    :param config: The deployment config (or a render context built on one).
    :param dev_wheel_staged: Whether the VA build context holds a staged dev
        wheel; it decides ``OSPREY_DEV`` and the version the recipe pins.
    :param site_build_args: The site's build args for the context. ``None``
        resolves them as a context carrying the VA ``Dockerfile`` receives
        them, the CA rewritten to its in-context name.
    :param osprey_version: The pinned framework version; ``None`` takes the
        image pin for *dev_wheel_staged*.
    :return: The identity.
    :raises ValueError: If the ``images`` block declares a value no image
        reference or build arg can carry.
    """
    from osprey.deployment.compose_generator import (
        context_site_build_args,
        resolve_image_axes,
        resolve_image_defaults,
        resolve_project_name,
    )
    from osprey.deployment.container_lifecycle import _resolve_prebuilt_images
    from osprey.version import get_image_pin_version

    config = dict(config)
    tag = resolve_image_defaults(config)[VA_IMAGE_KEY]
    prefix, _ = resolve_image_axes(config)
    services = config.get("services")
    block = services.get(_VA_SERVICE_KEY) if isinstance(services, Mapping) else None
    named = block.get("image") if isinstance(block, Mapping) else None
    if site_build_args is None:
        site_build_args = context_site_build_args(config)
    if osprey_version is None:
        osprey_version = get_image_pin_version(dev_wheel_staged)
    return VAImageIdentity(
        tag=tag,
        registry=prefix.rstrip("/") or None,
        prebuilt=_resolve_prebuilt_images(config),
        override=named if named and named != tag else None,
        build_args=MappingProxyType(
            va_build_args(
                osprey_version=osprey_version,
                project_name=resolve_project_name(config),
                site_build_args=site_build_args,
                dev_wheel_staged=dev_wheel_staged,
            )
        ),
    )


def va_image_identity(build_profile: Any, project_name: str) -> VAImageIdentity:
    """The VA image identity a build profile renders, derived before the render.

    The profile's ``config:`` block is read as the build renders it, with the
    ``deploy:`` block's contributions laid over it
    (:func:`osprey.cli.build_profile_deploy.build_lint_view`): in registry mode
    that names the registry, the registry-mode tag and the prebuilt switch
    wherever ``config:`` states none. The build args are those of a context
    without a dev wheel; :func:`va_image_identity_for_context` adds the dev
    args a staged context earns.

    :param build_profile: The parsed build profile (its ``config`` and
        ``deploy`` are read).
    :param project_name: The deployment's project name.
    :return: The identity.
    """
    return va_image_identity_from_config(_profile_config(build_profile, project_name))


def va_image_identity_for_context(
    identity: VAImageIdentity, context: Path | str
) -> VAImageIdentity:
    """*identity* with the dev args the staged build *context* earns.

    ``OSPREY_DEV`` and the dev version pin are present exactly when the
    context holds a staged dev wheel
    (:func:`~osprey.deployment.compose_generator.va_context_dev_wheel_staged`),
    and absent otherwise, whatever *identity* carried.

    :param identity: The identity the context was staged for.
    :param context: The staged VA build context.
    :return: The identity the context's image is built with.
    """
    from osprey.deployment.compose_generator import va_context_dev_wheel_staged
    from osprey.version import get_image_pin_version

    staged = va_context_dev_wheel_staged(context)
    args = identity.build_args
    return replace(
        identity,
        build_args=MappingProxyType(
            va_build_args(
                osprey_version=get_image_pin_version(staged),
                project_name=args["OSPREY_PROJECT_NAME"],
                site_build_args={k: v for k, v in args.items() if k not in _OWN_ARGS},
                dev_wheel_staged=staged,
            )
        ),
    )


# --- the engine image ------------------------------------------------------------------------

#: Where a build outside compose stages the VA image's context, under the repo.
#: Outside ``build/`` so the swap of a render never removes it; its last part is
#: the VA's context name, which is also the build cache key compose gives it.
ENGINE_IMAGE_CONTEXT = Path("var") / "engine-image" / "virtual_accelerator"

#: The module an image runs to answer for the engines it carries.
_ENGINE_HOST_MODULE = "osprey_connectors.simulation._engine_host"

#: What an image's Python says when it carries no engine host.
_NO_ENGINE_HOST = re.compile(r"No module named '?osprey_connectors")

#: The job of the scaffolded pipeline that runs ``osprey build``; ``CI_JOB_NAME``
#: names it inside that job.
_PIPELINE_JOB = ("CI_JOB_NAME", "render-build")

#: Lines of a failed run's output a refusal quotes.
_TAIL_LINES = 15

#: Version pairs already warned about in this process, so each skew warns once.
_warned_skews: set[tuple[str, str, str]] = set()

#: The render record of the engine image, beside ``facility.json`` in every render.
ENGINE_RECORD_FILE = "engine-packages.json"

#: Set to ``1`` to build the engine image where a registry or prebuilt one would
#: be pulled; the ``--force-engine-build`` flag of ``osprey build`` says the same.
FORCE_ENGINE_BUILD_ENV = "OSPREY_FORCE_ENGINE_BUILD"


@dataclass(frozen=True)
class EngineImage:
    """The image a build calls the declared engines in, and what it carries.

    :ivar ref: The image reference the engine calls run.
    :ivar mode: ``build`` when built here (under ``<tag>-engines-<digest>``,
        promoted to the identity's tag by :func:`promote_engine_image`),
        ``prebuilt`` when pulled under the identity's tag, ``override`` when
        ``services.virtual_accelerator.image`` names it.
    :ivar inventory: What the image reports it registers.
    :ivar runtime: The container command that produced it; ``None`` resolves
        the runtime again where it is needed.
    :ivar platform: The platform it runs under; ``None`` runs natively.
    :ivar served: The tag the VA serves it under once promoted, for a built
        image; ``None`` when ``ref`` already is that tag.
    """

    ref: str
    mode: Literal["build", "prebuilt", "override"]
    inventory: EngineInventory
    runtime: str | None = None
    platform: str | None = None
    served: str | None = None


@dataclass(frozen=True)
class _Declared:
    """What a declaration stages: its digest and the distributions it names."""

    digest: str
    distributions: tuple[str, ...]


def ensure_engine_image(
    repo_root: Path,
    build_profile: Any,
    declaration: EngineDeclaration,
    *,
    dev_mode: bool,
    project_name: str,
    force_build: bool = False,
) -> EngineImage:
    """The image that runs *declaration*'s engines, checked against it.

    The modes, in order:

    - **override** — ``services.virtual_accelerator.image`` names another
      image: that image, nothing built or installed;
    - **registry / prebuilt** — the identity's tag names a registry, or
      prebuilt images are on: the tag is pulled and used when its recorded
      declaration digest is this declaration's. Under prebuilt images a failed
      pull or another digest refuses; a registry image falls back to a build.
      *force_build* skips the pull;
    - **build** — the VA context is staged with the declaration under
      :data:`ENGINE_IMAGE_CONTEXT` and built with the identity's build args,
      the site's build flags (``--platform`` among them) and the build cache,
      under ``<identity tag>-engines-<digest[:12]>``. The served tag moves only
      when :func:`promote_engine_image` retags it.

    The image's inventory is then read and the image refused when it does not
    answer the declaration.

    :param repo_root: The deployment repo.
    :param build_profile: The parsed build profile (its ``config`` and
        ``deploy`` are read).
    :param declaration: The deployment's engine declaration.
    :param dev_mode: Whether ``--dev`` asks for the local wheel in a build.
    :param project_name: The deployment's project name.
    :param force_build: Build even where a registry or prebuilt image would be
        pulled.
    :return: The image.
    :raises EngineImageError: When the image cannot be had or does not carry
        the declared engines.
    """
    from osprey.deployment.compose_generator import resolve_image_platform

    config = _profile_config(build_profile, project_name)
    identity = va_image_identity(build_profile, project_name)
    runtime = _runtime(config, declaration)
    platform = resolve_image_platform(config)
    declared = _declared(declaration)

    image: EngineImage | None = None
    if identity.override is not None:
        inventory = read_inventory(identity.override, platform=platform, runtime=runtime)
        image = EngineImage(identity.override, "override", inventory, runtime, platform)
    elif not force_build and (identity.prebuilt or identity.registry is not None):
        image = _pulled(identity, declaration, declared, runtime=runtime, platform=platform)
    if image is None:
        image = _built(
            Path(repo_root),
            config,
            identity,
            declaration,
            dev_mode=dev_mode,
            runtime=runtime,
            platform=platform,
        )
    _refuse_unanswered(image, declaration, declared)
    return image


def promote_engine_image(image: EngineImage) -> None:
    """Retag a built engine image to the identity's tag, the one the VA serves.

    Called once the build's render is in place, so a build refused before then
    never changes the served image, and compose's own build of the same context
    is a cache hit. An override or pulled image already is what the VA runs:
    nothing to do.

    :param image: The image :func:`ensure_engine_image` returned.
    :raises EngineImageError: When the retag fails.
    """
    served = image.served
    if served is None or served == image.ref:
        return
    runtime = image.runtime or _runtime(None, None)
    done = _run([runtime, "tag", image.ref, served])
    if done.returncode != 0:
        raise EngineImageError(
            f"{image.ref} could not be tagged {served}:\n{_tail(done)}",
            "check the container runtime, then re-run `osprey build`",
        )


def read_inventory(
    image: str, *, platform: str | None, runtime: str | None = None
) -> EngineInventory:
    """What *image* registers, as its engine host states it.

    Runs ``<runtime> run --rm --network none [--platform p] <image> python -m
    osprey_connectors.simulation._engine_host --inventory``.

    :param image: The image reference.
    :param platform: The platform to run it under; ``None`` runs natively.
    :param runtime: The container command; ``None`` resolves this host's.
    :return: The inventory.
    :raises EngineImageError: When the image has no engine host, or its
        inventory cannot be read.
    """
    from osprey_connectors.simulation.engine_runtime import parse_inventory

    runtime = runtime or _runtime(None, None)
    argv = [runtime, "run", "--rm", "--network", "none"]
    if platform:
        argv.extend(["--platform", platform])
    argv.extend([image, "python", "-m", _ENGINE_HOST_MODULE, "--inventory"])
    done = _run(argv)
    if done.returncode != 0:
        if _NO_ENGINE_HOST.search(f"{done.stderr}\n{done.stdout}"):
            raise EngineImageError(
                f"{image} has no engine host: the OSPREY it carries is older than "
                f"osprey {_installed_osprey()}, which runs declared engines in the image",
                "rebuild the image with `osprey build`, or point "
                "services.virtual_accelerator.image at an image built by this OSPREY",
            )
        raise EngineImageError(
            f"the engine inventory of {image} could not be read:\n{_tail(done)}",
            "fix what the output names, then re-run `osprey build`",
        )
    try:
        return parse_inventory(_last_json(done.stdout))
    except ValueError as exc:
        raise EngineImageError(
            f"{image} answered the engine inventory with something unreadable: {exc}",
            "rebuild the image with `osprey build`",
        ) from None


def check_declared_engines(
    image: str,
    declared: Mapping[str, str],
    *,
    platform: str | None = None,
    runtime: str | None = None,
    source: str = "the engine declaration",
) -> None:
    """Refuse *image* unless it registers every engine *declared* names.

    The image is pulled first when it is not on this host, so a start checks
    the image it is about to run rather than failing later on a missing tag.

    :param image: The image reference a service will run.
    :param declared: Engine name -> distribution, as the render record states.
    :param platform: The platform to pull and run it under; ``None`` runs natively.
    :param runtime: The container command; ``None`` resolves this host's.
    :param source: The declaration the engines come from, for the refusal.
    :raises EngineImageError: When the image cannot be pulled, its inventory
        cannot be read, or a declared engine is not registered in it.
    """
    runtime = runtime or _runtime(None, None)
    failed = _unpulled(runtime, image, platform)
    if failed is not None:
        raise EngineImageError(
            f"{image} runs the engines {source} declares, and it is not on this host "
            f"and could not be pulled:\n{_tail(failed)}",
            "push or side-load the image, or point OSPREY_VA_IMAGE at an image this "
            "host can reach, then re-run `osprey up`",
        )
    inventory = read_inventory(image, platform=platform, runtime=runtime)
    missing = [
        f"{name!r} ({distribution})"
        for name, distribution in sorted(declared.items())
        if name not in inventory.engines
    ]
    if missing:
        raise EngineImageError(
            f"{image} does not carry the engine{'s' if len(missing) > 1 else ''} "
            f"{', '.join(missing)} declared in {source}",
            "rebuild the image with `osprey build`, or point OSPREY_VA_IMAGE (or "
            "services.virtual_accelerator.image) at an image that carries it",
        )


# --- binding the declared engines ------------------------------------------------------------


@dataclass(frozen=True)
class BoundEngines:
    """The declared engines a command reaches, and the image they run in.

    :ivar image: The engine image the route calls into.
    :ivar declaration: The deployment's engine declaration.
    :ivar engines: Each engine the declared packages register in the image,
        with the distribution registering it.
    """

    image: EngineImage
    declaration: EngineDeclaration
    engines: Mapping[str, str] = field(default_factory=dict)


@contextmanager
def bind_declared_engines(
    repo_root: Path,
    build_profile: Any,
    roots: FacilityRoots,
    *,
    project_name: str,
    dev_mode: bool,
    force_build: bool = False,
    use_recorded_image: bool = False,
) -> Iterator[BoundEngines | None]:
    """Reach the machine's declared engines in the engine image, for the block.

    With nothing declared under *roots*' machine root this yields ``None`` and
    touches no container runtime. Otherwise the image is had — by
    :func:`ensure_engine_image`, or, with *use_recorded_image*, the image the
    last build recorded in ``build/engine-packages.json`` (pulled when absent,
    its declaration digest checked against the declaration's) — and its engine
    route is bound for the block, so every engine lookup inside it answers a
    declared engine from the image.

    :param repo_root: The deployment repo.
    :param build_profile: The parsed build profile (its ``config`` and
        ``deploy`` are read).
    :param roots: The deployment's facility roots; the machine root holds the
        declaration, and both roots are mounted read-only into the engine host.
    :param project_name: The deployment's project name.
    :param dev_mode: Whether ``--dev`` asks for the local wheel in a build.
    :param force_build: Build even where a registry or prebuilt image would be
        pulled.
    :param use_recorded_image: Bind the image the last build recorded instead
        of having one; nothing is built.
    :return: The bound engines, or ``None`` when nothing is declared.
    :raises EngineImageError: When the image cannot be had, does not carry the
        declared engines, or (recorded) no build has recorded one for this
        declaration.
    :raises FacilityBuildError: When the declaration itself is refused.
    """
    from osprey_connectors.simulation.engine_runtime import engine_route
    from osprey_facility.engine_packages import read_declaration

    declaration = read_declaration(roots.machine)
    if declaration is None:
        yield None
        return
    if use_recorded_image:
        image = _recorded_image(Path(repo_root), build_profile, declaration, project_name)
    else:
        image = ensure_engine_image(
            repo_root,
            build_profile,
            declaration,
            dev_mode=dev_mode,
            project_name=project_name,
            force_build=force_build,
        )
    route = engine_route_for(image, declaration, roots)
    with engine_route(route):
        yield BoundEngines(image, declaration, MappingProxyType(dict(route.declared)))


def engine_route_for(
    image: EngineImage,
    declaration: EngineDeclaration,
    roots: FacilityRoots,
) -> EngineRoute:
    """The engine route that calls *declaration*'s engines in *image*.

    The route's host is ``<runtime> run --rm -i --network none`` of the image's
    engine host, each facility root mounted read-only at its own absolute path
    so a path an engine is handed means the same file in the image.

    :param image: The engine image.
    :param declaration: The deployment's engine declaration.
    :param roots: The deployment's facility roots.
    :return: The route.
    """
    from osprey_connectors.simulation.engine_runtime import EngineRoute

    declared = _declared_once(declaration)
    mounts: list[Path] = []
    for root in (roots.machine, roots.content):
        where = Path(root).resolve()
        if where not in mounts:
            mounts.append(where)
    runtime = image.runtime
    platform = image.platform

    def launcher(route: EngineRoute) -> list[str]:
        argv = [runtime or _runtime(None, declaration), "run", "--rm", "-i", "--network", "none"]
        if platform:
            argv.extend(["--platform", platform])
        for mount in route.mounts:
            argv.extend(["-v", f"{mount}:{mount}:ro"])
        argv.extend([route.image, "python", "-m", _ENGINE_HOST_MODULE, "--serve"])
        return argv

    return EngineRoute(
        key=f"{image.ref}@{declared.digest}",
        image=image.ref,
        inventory=image.inventory,
        declared=MappingProxyType(_declared_engines(image.inventory, declared)),
        declared_packages=declared.distributions,
        mounts=tuple(mounts),
        launcher=launcher,
    )


def write_engine_record(
    render_root: Path,
    image: EngineImage,
    declaration: EngineDeclaration,
    config: dict,
) -> None:
    """Write ``engine-packages.json`` into a render, beside its ``facility.json``.

    The record names the image the deployment serves — the identity's tag a
    built image is promoted to, else the pulled or named image — so a later
    command binds, pulls or checks exactly that image::

        {"source", "digest", "image", "engines": {name: distribution},
         "image_digest_tag", "solver"}

    ``image_digest_tag`` is the reference the build called into (informational).
    ``solver`` names the model solver's endpoints
    (:func:`osprey.services.model_solver.model_solver_endpoints` of *config*);
    ``null`` while none is deployed. Equal inputs give equal bytes in every render.

    :param render_root: The render's root, the directory holding ``facility.json``.
    :param image: The engine image the build bound.
    :param declaration: The deployment's engine declaration.
    :param config: The render's ``config.yml``, as a mapping.
    """
    from osprey.services.model_solver import model_solver_endpoints

    declared = _declared_once(declaration)
    record = {
        "source": declaration.source,
        "digest": declared.digest,
        "image": image.served or image.ref,
        "engines": _declared_engines(image.inventory, declared),
        "image_digest_tag": image.ref,
        "solver": model_solver_endpoints(config),
    }
    target = Path(render_root) / ENGINE_RECORD_FILE
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _recorded_image(
    repo_root: Path, build_profile: Any, declaration: EngineDeclaration, project_name: str
) -> EngineImage:
    """The image the last build recorded for *declaration*, present and checked."""
    from osprey.deployment.compose_generator import resolve_image_platform
    from osprey_connectors.workspace import BUILD_DIR_NAME

    source = declaration.source
    rebuild = "run `osprey build`, then re-run this command"
    record_file = repo_root / BUILD_DIR_NAME / ENGINE_RECORD_FILE
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
        ref = str(record["image"])
        recorded = str(record["digest"])
    except (OSError, ValueError, KeyError, TypeError):
        raise EngineImageError(
            f"{source} declares engine packages, and no build has recorded the image "
            f"that runs them ({BUILD_DIR_NAME}/{ENGINE_RECORD_FILE} is missing or unreadable)",
            rebuild,
        ) from None
    declared = _declared_once(declaration)
    if recorded != declared.digest:
        raise EngineImageError(
            f"{source} changed since the last build: {ref} carries the engine declaration "
            f"{recorded[:12]}, not {declared.digest[:12]}",
            rebuild,
        )
    config = _profile_config(build_profile, project_name)
    runtime = _runtime(config, declaration)
    platform = resolve_image_platform(config)
    failed = _unpulled(runtime, ref, platform)
    if failed is not None:
        raise EngineImageError(
            f"{ref}, the image the last build recorded for the engines {source} "
            f"declares, is not on this host and could not be pulled:\n{_tail(failed)}",
            rebuild,
        )
    inventory = read_inventory(ref, platform=platform, runtime=runtime)
    carried = inventory.declaration_digest
    if carried is not None and carried != declared.digest:
        raise EngineImageError(
            f"{ref} carries the engine declaration {carried[:12]}, "
            f"not {declared.digest[:12]}, the one {source} now states",
            rebuild,
        )
    image = EngineImage(ref, "prebuilt", inventory, runtime, platform)
    _refuse_unanswered(image, declaration, declared)
    return image


#: What :func:`_declared` staged, by declaration and its content digest: one
#: build writes a record into every render and stages the declaration once.
_declared_memo: dict[tuple[EngineDeclaration, str], _Declared] = {}


def _declared_once(declaration: EngineDeclaration) -> _Declared:
    """:func:`_declared`, staged once per declaration content in this process."""
    key = (declaration, declaration.digest())
    found = _declared_memo.get(key)
    if found is None:
        if len(_declared_memo) > 8:
            _declared_memo.clear()
        found = _declared_memo[key] = _declared(declaration)
    return found


# --- modes -----------------------------------------------------------------------------------


def _pulled(
    identity: VAImageIdentity,
    declaration: EngineDeclaration,
    declared: _Declared,
    *,
    runtime: str,
    platform: str | None,
) -> EngineImage | None:
    """The identity's tag pulled, when it carries this declaration; ``None`` to build."""
    tag = identity.tag
    switch = "turn prebuilt images off (prebuilt_images / OSPREY_PREBUILT_IMAGES) to build it here"
    done = _pull(runtime, tag, platform)
    if done.returncode != 0:
        if not identity.prebuilt:
            logger.info("%s could not be pulled; building it here", tag)
            return None
        # A prebuilt host may hold its images side-loaded, with no registry to
        # pull from: the tag already present here is the one to check.
        if _run([runtime, "image", "inspect", tag]).returncode != 0:
            raise EngineImageError(
                f"prebuilt images are on and {tag}, the image that runs the engines "
                f"{declaration.source} declares, could not be pulled and is not on "
                f"this host:\n{_tail(done)}",
                f"push it (the pipeline's images job builds and pushes it), or {switch}",
            )
        logger.info("%s could not be pulled; checking the copy on this host", tag)
    try:
        inventory = read_inventory(tag, platform=platform, runtime=runtime)
    except EngineImageError:
        if identity.prebuilt:
            raise
        logger.info("%s carries no readable engine inventory; building it here", tag)
        return None
    if inventory.declaration_digest != declared.digest:
        if identity.prebuilt:
            carried = (inventory.declaration_digest or "none")[:12]
            raise EngineImageError(
                f"prebuilt images are on and {tag} carries the engine declaration "
                f"{carried}, not {declared.digest[:12]}, the one {declaration.source} "
                "now states",
                f"push the image built from this commit (the pipeline's images job), or {switch}",
            )
        logger.info("%s carries another engine declaration; building it here", tag)
        return None
    return EngineImage(tag, "prebuilt", inventory, runtime, platform)


def _built(
    repo_root: Path,
    config: dict[str, Any],
    identity: VAImageIdentity,
    declaration: EngineDeclaration,
    *,
    dev_mode: bool,
    runtime: str,
    platform: str | None,
) -> EngineImage:
    """Build the VA image with the declaration, under a tag of its own."""
    from osprey.deployment.engine_context import ENGINE_PACKAGES_DIR
    from osprey.deployment.errors import CapturedProcessError

    context = _staged_context(repo_root, dev_mode=dev_mode, declaration=declaration)
    digest = (context / ENGINE_PACKAGES_DIR / "digest").read_text().strip()
    ref = f"{identity.tag}-engines-{digest[:12]}"
    try:
        _build_staged(repo_root, config, identity, context, ref, runtime=runtime)
    except CapturedProcessError as exc:
        raise EngineImageError(
            f"the virtual accelerator image with the engine packages "
            f"{declaration.source} declares did not build:\n{_spool_tail(exc.spool_path)}",
            f"fix what the output names (often a package {declaration.source} "
            "declares), then re-run `osprey build`"
            + (f" (full output: {exc.spool_path})" if exc.spool_path else ""),
        ) from None
    inventory = read_inventory(ref, platform=platform, runtime=runtime)
    return EngineImage(ref, "build", inventory, runtime, platform, served=identity.tag)


def build_va_image(repo_root: Path, config: Mapping[str, Any], *, dev_mode: bool) -> str:
    """Build the VA image of a deployment whose render holds no build context for it.

    A deployment that runs a virtual accelerator container has compose build
    its image from the context the render staged. One that runs none — the
    simulator served in process — still has work that runs in that image (the
    archive job, :mod:`osprey.simulation.archive_job`), so the same recipe is
    staged under :data:`ENGINE_IMAGE_CONTEXT` and built here, with the
    identity's build args, the site's build flags and the build cache, under
    the identity's own tag.

    Not for a deployment that declares engine packages: its image is built, and
    checked against the declaration, by ``osprey build``
    (:func:`ensure_engine_image`).

    :param repo_root: The deployment repo.
    :param config: The deployment's config.
    :param dev_mode: Whether ``--dev`` asks for the local wheel.
    :return: The tag the image was built under.
    :raises EngineImageError: When the image does not build.
    """
    from osprey.deployment.errors import CapturedProcessError

    plain = dict(config)
    identity = va_image_identity_from_config(plain)
    context = _staged_context(Path(repo_root), dev_mode=dev_mode, declaration=None)
    try:
        _build_staged(
            Path(repo_root), plain, identity, context, identity.tag, runtime=_runtime(plain, None)
        )
    except CapturedProcessError as exc:
        raise EngineImageError(
            f"the virtual accelerator image {identity.tag}, which the archive job runs, "
            f"did not build:\n{_spool_tail(exc.spool_path)}",
            "fix what the output names, then re-run the command"
            + (f" (full output: {exc.spool_path})" if exc.spool_path else ""),
        ) from None
    return identity.tag


def _staged_context(
    repo_root: Path, *, dev_mode: bool, declaration: EngineDeclaration | None
) -> Path:
    """Stage the bundled VA recipe afresh under :data:`ENGINE_IMAGE_CONTEXT`."""
    from osprey.cli.build_profile_presets import bundled_services_dir
    from osprey.deployment.compose_generator import VA_CONTEXT_NAME, stage_va_image_context

    context = repo_root / ENGINE_IMAGE_CONTEXT
    if context.exists():
        shutil.rmtree(context)
    stage_va_image_context(
        context,
        dev_mode=dev_mode,
        declaration=declaration,
        source_dir=str(bundled_services_dir() / VA_CONTEXT_NAME),
    )
    return context


def _build_staged(
    repo_root: Path,
    config: dict[str, Any],
    identity: VAImageIdentity,
    context: Path,
    ref: str,
    *,
    runtime: str,
) -> None:
    """Build the staged *context* under *ref*; the site CA leaves the context afterwards.

    :raises CapturedProcessError: When the build fails.
    """
    from osprey.deployment.build_cache import build_cache_args, run_image_build
    from osprey.deployment.build_progress import with_plain_build_progress
    from osprey.deployment.compose_generator import VA_CONTEXT_NAME
    from osprey.deployment.container_lifecycle import clear_staged_site_ca
    from osprey.deployment.subprocess_capture import run_captured

    args = va_image_identity_for_context(identity, context).build_args
    cmd = [runtime, "build", "-t", ref, "-f", str(context / "Dockerfile")]
    for name, value in args.items():
        cmd.extend(["--build-arg", f"{name}={value}"])
    try:
        cmd.extend(_site_flags(config, context, args))
        cmd.extend(build_cache_args(runtime, VA_CONTEXT_NAME))
        with_plain_build_progress(cmd)
        cmd.append(str(context))
        run_image_build(
            cmd,
            functools.partial(run_captured, spool_name="build-engine-image", repo_root=repo_root),
        )
    finally:
        clear_staged_site_ca(cmd, context)


def _site_flags(config: dict[str, Any], context: Path, args: Mapping[str, str]) -> list[str]:
    """The site's build flags for *context*, without the build args *args* already sets.

    :func:`~osprey.deployment.container_lifecycle.site_image_build_args` stages
    the site CA and adds ``--platform``; the site args it also states are the
    identity's own, from the same resolver.
    """
    from osprey.deployment.container_lifecycle import site_image_build_args

    flags = site_image_build_args(config, context)
    kept: list[str] = []
    for flag, value in zip(flags[::2], flags[1::2], strict=True):
        if flag == "--build-arg" and value.split("=", 1)[0] in args:
            continue
        kept.extend([flag, value])
    return kept


# --- refusals --------------------------------------------------------------------------------


def _refuse_unanswered(
    image: EngineImage, declaration: EngineDeclaration, declared: _Declared
) -> None:
    """Refuse *image* when what it carries does not answer *declaration*."""
    from packaging.utils import canonicalize_name

    from osprey_connectors.simulation.engines import ENGINE_HOST_PROTOCOL

    inventory = image.inventory
    source = declaration.source
    if inventory.protocol != ENGINE_HOST_PROTOCOL:
        raise EngineImageError(
            f"{image.ref} speaks engine-host protocol {inventory.protocol}; this OSPREY "
            f"speaks protocol {ENGINE_HOST_PROTOCOL}",
            "rebuild the image with `osprey build`, or install the OSPREY the image carries "
            f"(osprey {inventory.osprey})",
        )
    _warn_version_skew(image)

    installed = {canonicalize_name(name) for name in inventory.declared_distributions}
    registering = {canonicalize_name(entry.distribution) for entry in inventory.engines.values()}
    missing = [name for name in declared.distributions if name not in installed | registering]
    if missing:
        raise EngineImageError(
            f"{image.ref} does not carry {', '.join(missing)}, declared in {source}",
            "rebuild the image with `osprey build`"
            + (
                ", or point services.virtual_accelerator.image at an image that carries it"
                if image.mode == "override"
                else ""
            ),
        )
    engines = _declared_engines(inventory, declared)
    if not engines:
        raise EngineImageError(
            f"the packages {source} declares register no engine in {image.ref}",
            "declare the package whose `osprey.simulation.engines` entry point names the "
            "engine your models use",
        )
    for name in sorted(engines):
        registrants = sorted(set(inventory.registrants.get(name, ())))
        if len(registrants) > 1:
            raise EngineImageError(
                f"engine {name!r} is registered by {len(registrants)} distributions in "
                f"{image.ref}: {', '.join(registrants)}",
                f"keep one of them in {source}, or rename the engine in one of them",
            )


def _declared_engines(inventory: EngineInventory, declared: _Declared) -> dict[str, str]:
    """Each engine the declared packages register in the image, with its distribution.

    The image's own list of installed distributions answers for this
    declaration only when the image carries this declaration; it then also
    names path packages that state no name.
    """
    from packaging.utils import canonicalize_name

    ours = set(declared.distributions)
    if inventory.declaration_digest == declared.digest:
        ours |= {canonicalize_name(name) for name in inventory.declared_distributions}
    return {
        name: entry.distribution
        for name, entry in sorted(inventory.engines.items())
        if canonicalize_name(entry.distribution) in ours
    }


def _warn_version_skew(image: EngineImage) -> None:
    """Warn, once per process, when the image carries another OSPREY version."""
    installed = _installed_osprey()
    carried = image.inventory.osprey
    if carried == installed or "unknown" in (carried, installed):
        return
    key = (image.ref, carried, installed)
    if key in _warned_skews:
        return
    _warned_skews.add(key)
    logger.warning(
        "%s carries osprey %s; installed osprey is %s. Re-run `osprey build` to pick up "
        "framework changes.",
        image.ref,
        carried,
        installed,
    )


# --- helpers ---------------------------------------------------------------------------------


def _profile_config(build_profile: Any, project_name: str) -> dict[str, Any]:
    """The deployment config *build_profile* renders, as :func:`va_image_identity` reads it."""
    from osprey.cli.build_profile_archiver import _expand_dotted
    from osprey.cli.build_profile_deploy import build_lint_view

    view = build_lint_view(
        getattr(build_profile, "deploy", None),
        getattr(build_profile, "config", None) or {},
        project_name,
        # No repo root here, so no render to project: the image identity reads
        # none of them.
        groups=(),
    )
    config = _expand_dotted(view)
    config["project_name"] = project_name
    return config


def _runtime(config: Mapping[str, Any] | None, declaration: EngineDeclaration | None) -> str:
    """The deployment's container command, or the refusal naming why there is none."""
    from osprey.deployment.runtime_helper import get_runtime_command

    try:
        return get_runtime_command(config)[0]
    except RuntimeError as exc:
        what = (
            f"{declaration.source} declares engine packages, which run only in the "
            "virtual accelerator's image, and"
            if declaration is not None
            else "the engine image needs a container runtime, and"
        )
        variable, job = _PIPELINE_JOB
        remedy = (
            "re-run `osprey scaffold ci` so the render-build job can run a container runtime"
            if os.environ.get(variable) == job
            else "install Docker or Podman on this host (or set container_runtime), "
            "then re-run `osprey build`"
        )
        raise EngineImageError(
            f"{what} no container runtime is usable here: {exc}", remedy
        ) from None


def _declared(declaration: EngineDeclaration) -> _Declared:
    """Stage *declaration*'s engine packages aside, for their digest and distribution names.

    The staging is the one producer of both: the digest folds the dependency
    cutoff it settles, and a path package's distribution name is read there.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename

    from osprey.deployment.engine_context import stage_engine_packages

    with tempfile.TemporaryDirectory(prefix="osprey-engine-declaration-") as scratch:
        staged = stage_engine_packages(Path(scratch), declaration)
        if staged is None:  # pragma: no cover - a declaration always stages
            raise ValueError("an engine declaration staged nothing")
        entries = json.loads((staged.path / "declaration.json").read_text())["packages"]
    names: list[str] = []
    for entry in entries:
        if entry["form"] == "requirement":
            name = Requirement(entry["spec"]).name
        elif entry["form"] == "wheel":
            name = str(parse_wheel_filename(Path(entry["spec"]).name)[0])
        else:
            name = entry.get("name")
        if name:
            canonical = str(canonicalize_name(name))
            if canonical not in names:
                names.append(canonical)
    return _Declared(digest=staged.digest, distributions=tuple(names))


#: Seconds each runtime verb may take before the engine image gives up on it.
_TIMEOUTS = {"pull": 1800, "run": 600, "image": 120, "tag": 120}


def _pull(runtime: str, ref: str, platform: str | None) -> subprocess.CompletedProcess[str]:
    """``<runtime> pull [--platform p] <ref>``."""
    argv = [runtime, "pull"]
    if platform:
        argv.extend(["--platform", platform])
    return _run([*argv, ref])


def _unpulled(
    runtime: str, ref: str, platform: str | None
) -> subprocess.CompletedProcess[str] | None:
    """*ref* made present on this host: ``None`` once it is, else the failed pull."""
    if _run([runtime, "image", "inspect", ref]).returncode == 0:
        return None
    done = _pull(runtime, ref, platform)
    return None if done.returncode == 0 else done


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run one short runtime command, its output captured as text.

    :raises EngineImageError: When the command outlasts its verb's timeout.
    """
    argv = list(argv)
    timeout = _TIMEOUTS.get(argv[1] if len(argv) > 1 else "", 600)
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise EngineImageError(
            f"`{' '.join(argv)}` did not finish within {timeout} s",
            "check that the container runtime answers (and the registry, for a pull), "
            "then re-run `osprey build`",
        ) from None


def _installed_osprey() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("osprey-framework")
    except PackageNotFoundError:
        return "unknown"


def _last_json(stdout: str) -> Mapping[str, object]:
    for line in reversed(stdout.splitlines()):
        if line.lstrip().startswith("{"):
            try:
                found = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"not JSON: {exc}") from None
            if isinstance(found, Mapping):
                return found
    raise ValueError("no inventory JSON in the output")


def _tail(done: subprocess.CompletedProcess[str]) -> str:
    text = "\n".join(part for part in (done.stdout, done.stderr) if part)
    return "\n".join(text.strip().splitlines()[-_TAIL_LINES:]) or "(no output)"


def _spool_tail(spool: Path | None) -> str:
    if spool is None:
        return "(the output went to the terminal)"
    try:
        lines = Path(spool).read_text(errors="replace").strip().splitlines()
    except OSError:
        return f"(output in {spool})"
    return "\n".join(lines[-_TAIL_LINES:]) or "(no output)"
