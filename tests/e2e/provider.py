"""Which provider, and which model, an end-to-end run builds with.

Two environment variables decide it and this module is where they meet, so the
precedence between them is stated once rather than rediscovered at each call
site. A benchmark cell's facts about the model it serves (its context window,
whether it takes images) are read here too, and written into the catalog of
each project the cell builds. It carries no pytest fixtures on purpose: the
root ``tests/conftest.py`` needs the same answer to gate the lanes on a
credential, and one conftest importing another is not a seam worth opening.
"""

import functools
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from osprey.profiles.providers import PROVIDERS_FILENAME, load_provider_catalog

#: Environment variable naming the provider the build-and-run e2e lanes drive.
#:
#: These lanes init a real deployment repo and run an agent against it, so they
#: need a provider whose credential the runner actually holds. That is one fact
#: about a CI environment, not about OSPREY: a facility running this suite on
#: its own gateway sets this variable and the lanes follow it, instead of
#: patching four modules that each spelled one gateway's name inline.
E2E_PROVIDER_ENV = "OSPREY_E2E_PROVIDER"

#: Environment variable overriding the provider of *every* project a run builds,
#: whatever each call site pinned. The benchmark matrix sets it per cell.
FORCE_PROVIDER_ENV = "OSPREY_E2E_FORCE_PROVIDER"

#: Names the one model a whole run uses, whatever each call site pinned.
FORCE_MODEL_ENV = "OSPREY_E2E_FORCE_MODEL"

#: A JSON mapping of catalog facts about the model a benchmark cell serves,
#: written into the forced provider's entry of every project the cell builds
#: (:func:`apply_catalog_overlay`). The matrix sets it per cell from the cell's
#: provider entry and model row; empty means no overlay.
CATALOG_OVERLAY_ENV = "OSPREY_E2E_CATALOG_OVERLAY"

#: The catalog keys an overlay may carry. They are facts about the served
#: model, which a bench host knows and the packaged catalog cannot. Where the
#: endpoint is and how to authenticate stay with the routing variables.
CATALOG_OVERLAY_KEYS = ("context_window", "supports_images")


#: Marks a test that reaches no model, and so runs in a session that names no provider.
MODEL_FREE_MARKER = "model_free"

#: How many unmarked node ids the refusal names; the rest it counts.
REFUSAL_LISTED_TESTS = 20


def provider_refusal(*, unmarked: Sequence[str] = ()) -> str:
    """What to tell a run that has not said which provider it builds with.

    The providers are read from the registry's own key table rather than listed
    here, so the refusal cannot name a set OSPREY does not have.

    Args:
        unmarked: Node ids of the selected tests that do not carry
            :data:`MODEL_FREE_MARKER`. When given, the refusal names the first
            :data:`REFUSAL_LISTED_TESTS` of them, counts the rest, and says how
            to select only the tests that reach no model.
    """
    from osprey.models.provider_registry import PROVIDER_API_KEYS

    known = ", ".join(sorted(PROVIDER_API_KEYS))
    message = (
        f"This end-to-end run names no provider. Set {E2E_PROVIDER_ENV} to the provider "
        f"whose credential this environment holds, or {FORCE_PROVIDER_ENV} to point the "
        f"whole suite at one provider. Known providers: {known}."
    )
    if not unmarked:
        return message
    named = ", ".join(unmarked[:REFUSAL_LISTED_TESTS])
    rest = len(unmarked) - REFUSAL_LISTED_TESTS
    if rest > 0:
        named += f" … and {rest} more"
    return (
        f"{message} These selected tests are not marked {MODEL_FREE_MARKER}: {named}. "
        f"To run only the tests that reach no model, add -m {MODEL_FREE_MARKER}."
    )


def e2e_provider() -> str:
    """The provider these lanes build their deployment repo with.

    No constant stands behind the two variables. A gateway is whoever runs it,
    so a run that named none is refused by name instead of being sent somewhere
    a default happened to point. The override is honored first: the benchmark
    runner requires it and sets nothing else.

    Raises:
        RuntimeError: when neither variable names a provider.
    """
    forced = os.environ.get(FORCE_PROVIDER_ENV, "").strip()
    if forced:
        return forced
    selected = os.environ.get(E2E_PROVIDER_ENV, "").strip()
    if selected:
        return selected
    raise RuntimeError(provider_refusal())


#: The long-lived token ``claude setup-token`` issues for a Claude subscription.
#: Claude Code reads it wherever it runs, so it is how a login reaches a launch
#: that has its own ``CLAUDE_CONFIG_DIR`` or runs in a container.
CLAUDE_LOGIN_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"


def runs_on_claude_login() -> bool:
    """Whether this run's agent signs in with a Claude login instead of a key.

    The rule is the product's own: a provider whose adapter declares
    ``supports_interactive_login`` launches on the login when its key variable
    is unset. A run that names such a provider and holds no key for it is a
    login run; nothing else selects one. A run that named no provider is not.
    """
    from osprey.models.provider_registry import PROVIDER_API_KEYS, get_provider_registry

    try:
        provider = e2e_provider()
    except RuntimeError:
        return False
    key_var = PROVIDER_API_KEYS.get(provider)
    if not key_var or os.environ.get(key_var):
        return False
    adapter = get_provider_registry().get_provider(provider)
    return bool(adapter is not None and adapter.supports_interactive_login)


@functools.cache
def claude_signed_in() -> bool:
    """Whether Claude Code on this host holds a Claude login.

    True when the login token is in the environment, or when the CLI itself
    reports a ``claude.ai`` sign-in. Asked once per session. Never raises: a
    missing CLI or an unreadable answer reads as not signed in.
    """
    if os.environ.get(CLAUDE_LOGIN_TOKEN_ENV):
        return True
    env = {name: value for name, value in os.environ.items() if name != "CLAUDECODE"}
    try:
        status = subprocess.run(
            ["claude", "auth", "status"], capture_output=True, text=True, timeout=30, env=env
        )
        report = json.loads(status.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return False
    return (
        isinstance(report, dict)
        and report.get("loggedIn") is True
        and report.get("authMethod") == "claude.ai"
    )


def declared_supports_images(provider: str) -> bool | None:
    """The ``supports_images`` *provider*'s packaged catalog entry declares, or ``None``.

    ``None`` leaves the answer to the provider's adapter class, as a build does
    for an entry that says nothing. The session proxy passes this on, so a
    benchmark cell carries images exactly when a deployment built with the
    same catalog would. A cell's own overlay (:func:`catalog_overlay`) answers
    first for the provider it describes, since the projects the cell builds
    carry that value in their catalog.
    """
    if provider == _forced_provider() and "supports_images" in (overlay := catalog_overlay()):
        return bool(overlay["supports_images"])
    entry = load_provider_catalog(None).entries.get(provider)
    if not isinstance(entry, dict) or "supports_images" not in entry:
        return None
    return bool(entry["supports_images"])


def _forced_provider() -> str:
    """The provider the override names, stripped; empty when it names none."""
    return os.environ.get(FORCE_PROVIDER_ENV, "").strip()


def catalog_overlay() -> dict[str, Any]:
    """The catalog facts this run's cell declares for its provider, or ``{}``.

    Read the way the other overrides of this module are: stripped, and empty
    means unset.

    Raises:
        ValueError: when :data:`CATALOG_OVERLAY_ENV` is not a JSON mapping of
            :data:`CATALOG_OVERLAY_KEYS`.
    """
    raw = os.environ.get(CATALOG_OVERLAY_ENV, "").strip()
    if not raw:
        return {}
    try:
        overlay = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{CATALOG_OVERLAY_ENV} is not JSON: {exc}") from exc
    if not isinstance(overlay, dict) or not set(overlay) <= set(CATALOG_OVERLAY_KEYS):
        raise ValueError(
            f"{CATALOG_OVERLAY_ENV} must be a JSON mapping of "
            f"{', '.join(CATALOG_OVERLAY_KEYS)}, got {raw!r}."
        )
    return overlay


def apply_catalog_overlay(repo: Path) -> None:
    """Write the cell's catalog facts into *repo*'s ``providers.yml``.

    Called between ``osprey init`` and ``osprey build``
    (:func:`tests.e2e.project_build.init_and_build`). ``osprey init`` leaves
    the packaged catalog in the repo and the build renders that file into
    ``api.providers``, so a fact written here reaches the agent the way an
    operator's edit of the file does: the served context window through the
    entry's ``context_window``, and so on. The forced model is listed under
    the entry's ``models`` as well, as a host serving it would list it.

    With no overlay the file is not opened. The values are not checked here:
    the build validates the catalog it reads.

    Args:
        repo: The deployment repo root ``osprey init`` just wrote.

    Raises:
        RuntimeError: when an overlay is set and :data:`FORCE_PROVIDER_ENV`
            names no provider, or the repo's catalog has no entry for it.
    """
    overlay = catalog_overlay()
    if not overlay:
        return
    provider = _forced_provider()
    if not provider:
        raise RuntimeError(
            f"{CATALOG_OVERLAY_ENV} is set but {FORCE_PROVIDER_ENV} names no provider "
            f"whose catalog entry it describes."
        )
    path = Path(repo) / PROVIDERS_FILENAME
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    entry = (catalog.get("providers") or {}).get(provider)
    if not isinstance(entry, dict):
        raise RuntimeError(
            f"{CATALOG_OVERLAY_ENV} describes provider {provider!r}, which {path} does not declare."
        )
    entry.update(overlay)
    model = forced_model()
    if model is not None and model not in entry.setdefault("models", []):
        entry["models"].append(model)
    path.write_text(yaml.safe_dump(catalog, sort_keys=False), encoding="utf-8")


def build_provider(pinned: str) -> str:
    """The provider to build a project with, given what the call site pinned.

    Suite-wide override (CBORG model-matrix, issue #259): when
    :data:`FORCE_PROVIDER_ENV` names a provider it replaces the per-call-site
    ``pinned`` value so the *entire* ``tests/e2e/`` suite can be pointed at one
    provider without editing each fixture. Paired with ``OSPREY_E2E_FORCE_MODEL``
    (honored in ``sdk_helpers._resolve_project_spec``), which collapses all
    tiers onto a single model id.

    The override is read the way :func:`e2e_provider` reads it — stripped, and
    empty means unset — so the two functions of this module agree on what the
    same shell said.
    """
    forced = os.environ.get(FORCE_PROVIDER_ENV, "").strip()
    return forced or pinned


#: The model a lane builds with when its call site names none.
#:
#: The suite's per-query ``max_budget_usd`` caps are sized for this model, so a
#: lane that names a provider and no model runs it rather than the default the
#: provider's catalog entry gives a deployment. The id is the one the
#: ``als-apg`` gateway serves, and direct Anthropic answers to it as well.
#: ``OSPREY_E2E_FORCE_MODEL`` still replaces it at run time.
E2E_MODEL = "claude-haiku-5-5"


def forced_model() -> str | None:
    """The one model the run was told to use everywhere, or ``None``.

    Read the way :func:`build_provider` reads its override: stripped, and empty
    means unset.
    """
    return os.environ.get(FORCE_MODEL_ENV, "").strip() or None


def build_model(pinned: str | None) -> str:
    """The model to build a project with, given what the call site pinned.

    A call site that names a model keeps it. One that names none builds with
    :data:`E2E_MODEL`, never the provider's catalog default: the budgets the
    suite asserts against are that model's.

    :data:`FORCE_MODEL_ENV` replaces both. The build writes each agent's model
    id into that agent's own definition, and a subagent runs the id written
    there, so a model forced only when the query is sent reaches the main agent
    and leaves every subagent on the model the project was built with.
    """
    forced = forced_model()
    if forced is not None:
        return forced
    return pinned if pinned is not None else E2E_MODEL


def gateway_base_url(provider: str, env_var: str) -> str | None:
    """The endpoint an end-to-end lane calls for one catalog provider.

    The packaged provider catalog is where a gateway's address is written, so
    a lane reads it there rather than keeping a second copy that drifts when
    the catalog is re-pointed. ``env_var`` is an override, not the address: a
    runner that reaches the gateway somewhere else names that host, and the
    catalog's own entry stands for everyone else.

    A catalog entry may decline to name a host and defer to a shell instead
    (``base_url: ${SOME_VAR}``). That is a reference, not an address, and
    this reader does not expand it: with no override exported such a provider
    has no endpoint and the caller has no route to offer.

    Args:
        provider: Entry name in the catalog, as ``provider:`` spells it.
        env_var: Environment variable overriding that entry's address.

    Returns:
        The endpoint to call, or ``None`` when neither the environment nor
        the catalog names one.
    """
    from osprey.profiles.providers import load_provider_catalog

    override = os.environ.get(env_var, "").strip()
    if override:
        return override
    entry = load_provider_catalog(None).entries.get(provider) or {}
    packaged = str(entry.get("base_url", "")).strip()
    if not packaged or packaged.startswith("${"):
        return None
    return packaged
