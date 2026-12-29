"""The web terminal's proxy rewrite leaves this page's paths to other panels alone.

The proxy rebases quoted root-absolute ``/api/`` literals in served JS onto the
serving panel's mount. The PV page reaches ARIEL's search through
``panelUrl('ariel', 'api/search')``, a rest with no leading slash, so the
rewrite must not turn it into a Channels route. The machine-state client reaches
its application the same way.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.interfaces.web_terminal.routes.proxy import _rewrite_content

_JS = Path(__file__).parents[3] / "src/osprey/interfaces/channel_finder/static/js"


def _ariel_lines(body: str) -> list[str]:
    return [line for line in body.splitlines() if "ariel" in line or "api/search" in line]


@pytest.mark.parametrize("module", ["directory-api.js", "channel-page.js"])
@pytest.mark.parametrize("outer", ["", "/u/a"])
def test_the_ariel_search_path_survives_the_rewrite(module: str, outer: str) -> None:
    body = (_JS / module).read_text(encoding="utf-8")
    rewritten = _rewrite_content(body, "channel-finder", outer)

    assert _ariel_lines(rewritten) == _ariel_lines(body)
    assert "/panel/channel-finder/api/search" not in rewritten


def test_the_page_names_the_search_as_a_rest_and_the_rewrite_still_works() -> None:
    page = (_JS / "channel-page.js").read_text(encoding="utf-8")
    assert "panelUrl('ariel', 'api/search')" in page
    assert "'/panel/" not in page and '"/panel/' not in page and "`/panel/" not in page

    api = (_JS / "directory-api.js").read_text(encoding="utf-8")
    assert "'/u/a/panel/channel-finder/api/directory/logbook/availability'" in _rewrite_content(
        api, "channel-finder", "/u/a"
    )


def test_the_alarm_route_is_rebased_onto_the_panel_mount() -> None:
    api = (_JS / "directory-api.js").read_text(encoding="utf-8")
    assert "`/u/a/panel/channel-finder/api/directory/alarms${" in _rewrite_content(
        api, "channel-finder", "/u/a"
    )


@pytest.mark.parametrize("outer", ["", "/u/a"])
def test_the_machine_state_routes_are_not_taken_for_routes_of_this_panel(outer: str) -> None:
    client = (_JS / "machine-state-api.js").read_text(encoding="utf-8")
    assert "panelUrl('machine-state', " in client
    # The imports are relative and every route is a rest: nothing to rebase.
    assert _rewrite_content(client, "channel-finder", outer) == client
