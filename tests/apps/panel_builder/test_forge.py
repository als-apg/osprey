"""Panel builder's forge: the SDK's client, named by the ``PANEL_BUILDER_*`` variables.

The client itself is tested in ``tests/apps/test_sdk_forge.py``.
"""

from __future__ import annotations

import pytest
from panel_builder_app import APP_NAME, server

from osprey.apps.sdk import forge

TOKEN = "tok-" + "t" * 20


def env(kind: str, **more: str) -> dict[str, str]:
    return {
        "PANEL_BUILDER_FORGE": kind,
        "PANEL_BUILDER_TOKEN": TOKEN,
        "PANEL_BUILDER_PROJECT": "group/library",
    } | more


def test_the_panel_builder_variables_name_the_sdk_client() -> None:
    assert isinstance(server.forge_from_env(env("GitHub")), forge.GitHub)
    gitlab = server.forge_from_env(env("gitlab", PANEL_BUILDER_FORGE_URL="https://git.example"))
    assert isinstance(gitlab, forge.GitLab)


def test_the_profile_key_is_the_apps_own_service_env() -> None:
    assert server.PROFILE_ENV_KEY == f"apps.{APP_NAME}.services.{APP_NAME}.env"


@pytest.mark.parametrize(
    "missing", ["PANEL_BUILDER_FORGE", "PANEL_BUILDER_TOKEN", "PANEL_BUILDER_PROJECT"]
)
def test_without_a_forge_a_token_or_a_project_sharing_is_not_set_up(missing: str) -> None:
    values = env("github") | {missing: " "}
    with pytest.raises(forge.ForgeNotConfigured) as raised:
        server.forge_from_env(values)
    said = str(raised.value)
    assert said.startswith(f"sharing a screen is not set up on this deployment: {missing}")
    assert f"names them under {server.PROFILE_ENV_KEY} in profile.yml" in said
    assert TOKEN not in said


@pytest.mark.parametrize(
    ("values", "said"),
    [
        (env("gitlab"), "PANEL_BUILDER_FORGE_URL"),
        (env("bitbucket"), "PANEL_BUILDER_FORGE is 'bitbucket'; it names gitlab or github"),
        (env("github", PANEL_BUILDER_PROJECT="library"), "PANEL_BUILDER_PROJECT names"),
    ],
)
def test_a_forge_that_is_named_wrongly_is_refused_in_words(
    values: dict[str, str], said: str
) -> None:
    with pytest.raises(forge.ForgeNotConfigured, match=said):
        server.forge_from_env(values)
