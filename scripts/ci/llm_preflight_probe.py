#!/usr/bin/env python3
"""Pre-flight check that the provider the end-to-end lanes name answers a model call.

A model-spending lane runs this first, so a missing key, a rotated key or an
outage reds the lane in seconds instead of failing deep inside its first agent
turn. The call is the provider adapter's own health check, so the probe reaches
the endpoint the lanes reach, with the credential they hold, whichever provider
the workflow names.

Usage: uv run python scripts/ci/llm_preflight_probe.py
  OSPREY_E2E_FORCE_PROVIDER, OSPREY_E2E_PROVIDER
                           the provider the lanes build with (ci.yml names it at
                           workflow level); the first one set is used.
  <the provider's key>     the variable the provider registry names for it (the
                           lane's step-level secret).
  OSPREY_E2E_FORCE_MODEL   the model the probe asks for.
"""

from __future__ import annotations

import os
import sys

#: How long the one model call may take before the probe reports it.
PROBE_TIMEOUT_S = 30.0


def _named(*variables: str) -> str:
    """The first of *variables* the environment sets, stripped; empty when none does."""
    for variable in variables:
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    return ""


def probe() -> tuple[bool, str]:
    """Ask the named provider for one model call.

    Returns:
        Whether the provider answered, and one line saying what happened.
    """
    from osprey.models.provider_registry import PROVIDER_API_KEYS, get_provider_registry
    from osprey.profiles.providers import load_provider_catalog

    provider = _named("OSPREY_E2E_FORCE_PROVIDER", "OSPREY_E2E_PROVIDER")
    if not provider:
        return False, "OSPREY_E2E_PROVIDER is not set (ci.yml names it at workflow level)"
    model = _named("OSPREY_E2E_FORCE_MODEL")
    if not model:
        return False, "OSPREY_E2E_FORCE_MODEL is not set"
    adapter = get_provider_registry().get_provider(provider)
    if adapter is None:
        return False, f"{provider} is not a provider this OSPREY knows"
    key_variable = PROVIDER_API_KEYS.get(provider)
    key = _named(key_variable) if key_variable else None
    if key_variable and not key:
        return False, (
            f"{key_variable} secret is not set on this runner "
            "(check the repository secrets; every model-spending lane needs it)"
        )
    entry = load_provider_catalog(None).entries.get(provider) or {}
    stated = str(entry.get("base_url", "")).strip()
    # A catalog entry that defers to a shell variable names no host here.
    base_url = stated if stated and not stated.startswith("${") else adapter.default_base_url
    healthy, message = adapter().check_health(
        key, base_url, timeout=PROBE_TIMEOUT_S, model_id=model
    )
    return healthy, f"{provider} at {base_url}, model {model}: {message}"


def main() -> int:
    healthy, message = probe()
    if healthy:
        print(f"✅ model provider reachable ({message})")
        return 0
    print(f"❌ model provider probe failed ({message})")
    print("   If the key was refused: rotate the secret the lane holds.")
    print("   If the provider is down: rerun the lane once it is back.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
