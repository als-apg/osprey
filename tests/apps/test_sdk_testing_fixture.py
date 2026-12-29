"""An application's own tests build a synthetic deployment, render it and run the backend on it.

Everything here goes through :mod:`osprey.apps.sdk.testing` alone, the way a test
suite in a deployment repository would: the application is a copy ``osprey app
new`` made, the facility is the SDK's own small tree, and the backend is served
in process against the render one login made of it.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner
from fastapi.testclient import TestClient

from osprey.apps.sdk import WriteVerdict, write_verdict
from osprey.apps.sdk.testing import (
    Deployment,
    RenderedTree,
    ServedTree,
    plain_tree,
    synthetic_deployment,
)
from osprey.cli.templates.claude_code import skill_sources
from osprey_connectors.simulation.engines import wired_channels
from tests._facility_file import write_facility_document, write_facility_v4
from tests.facility._fixture_kind import (
    FACTS,
    KIND,
    PACKAGE_DIR,
    PYPROJECT,
    SOURCE,
    fake_wheel,
    fixture_tree,
    install,
    read_entry_points_afresh,
)

APP = "probe-app"
PACKAGE = "probe_app"
CHANNEL = "Q1:RB"


def _new_app(parent: Path, name: str) -> Path:
    """A fresh application, as ``osprey app new`` writes it into a repository of its own."""
    from osprey.cli.app_cmd import app

    source = parent / "source"
    source.mkdir()
    (source / "profile.yml").write_text("name: source\n", encoding="utf-8")
    made = CliRunner().invoke(app, ["new", name, "--repo", str(source)])
    assert made.exit_code == 0, made.output
    return source / "apps" / name


def _importable(app_dir: Path, package: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the application's source on the path for the test, nothing of it imported yet."""
    monkeypatch.syspath_prepend(str(app_dir))
    for module in [name for name in sys.modules if name.split(".")[0] == package]:
        monkeypatch.delitem(sys.modules, module)


@pytest.fixture
def app_source(tmp_path: Path) -> Path:
    return _new_app(tmp_path, APP)


@pytest.fixture(scope="module")
def rendered_app_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The application :func:`rendered` holds, made once for the module."""
    return _new_app(tmp_path_factory.mktemp("rendered-app"), APP)


@pytest.fixture
def backend(rendered_app_source: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The rendered application's backend module, imported afresh from its own source."""
    _importable(rendered_app_source, PACKAGE, monkeypatch)
    yield importlib.import_module(f"{PACKAGE}.server")


def _deployment(tmp_path: Path, app_source: Path, **kwargs: Any) -> Deployment:
    return synthetic_deployment(
        tmp_path / "site",
        apps={APP: app_source},
        profile={"apps": {APP: {"config": {"channel": CHANNEL}}}},
        **kwargs,
    )


@pytest.fixture(scope="module")
def rendered(
    tmp_path_factory: pytest.TempPathFactory, rendered_app_source: Path
) -> tuple[Deployment, RenderedTree]:
    """One deployment with two logins, built once for the tests below that take it.

    Shared because those tests only read the render and serve a backend on it:
    serving reads the build's compose and config and writes the served
    configuration beside the login's render, one file per map of tiers. A
    backend's request adds its record spool under ``var/spool``, which none of
    them reads, and a test of a write puts the owner's switch at ``asked``, which
    no test needs ``off``. A test that changes the deployment builds its own from
    :func:`_deployment`.
    """
    deployment = _deployment(
        tmp_path_factory.mktemp("rendered"),
        rendered_app_source,
        logins={"operator": "asked", "viewer": "never"},
    )
    return deployment, deployment.build()


def test_the_build_renders_one_config_per_login_with_its_write_ceiling(rendered) -> None:
    _deployment, tree = rendered

    assert set(tree.configs) == {"operator", "viewer"}
    writes = {login: tree.config(login)["control_system"]["writes"] for login in tree.configs}
    assert writes == {"operator": "asked", "viewer": "never"}


def test_the_render_map_is_read_from_the_repository_without_web_terminals(rendered) -> None:
    # The synthetic deployment runs no web terminals, so its build writes no
    # render catalog; the map is computed from the repository's render groups.
    _deployment, tree = rendered

    host = yaml.safe_load((tree.build_dir / "config.yml").read_text(encoding="utf-8"))
    assert "renders" not in ((host.get("modules") or {}).get("web_terminals") or {})
    for login, path in tree.configs.items():
        assert path.is_file(), login


def test_the_render_holds_the_facility_and_the_applications_skill(rendered) -> None:
    _deployment, tree = rendered

    assert {c["id"] for c in tree.facility["channels"]} >= {"Q1:SP", "Q1:RB", "BPM1:X"}
    # Every other skill on the render is a bundled one.
    assert set(tree.skills("operator")) - set(skill_sources()) == {APP}
    assert tree.skills("operator")[APP].read_text(encoding="utf-8").startswith("---")


def _private_render(tree: RenderedTree, parent: Path) -> tuple[Path, dict[str, Any]]:
    """A copy of the built repository and its facility document without the header."""
    copy = parent / "repo"
    shutil.copytree(tree.root, copy, symlinks=True)
    document = dict(tree.facility)
    document.pop("schema", None)
    return copy, document


@pytest.mark.foreign_header
def test_a_render_whose_facility_file_is_v3_is_refused_naming_the_rebuild(
    rendered, tmp_path: Path
) -> None:
    _deployment, tree = rendered
    copy, document = _private_render(tree, tmp_path)
    path = write_facility_document(copy / "build", document, schema="osprey.facility.facility/3")

    with pytest.raises(ValueError) as raised:
        RenderedTree.read(copy)

    assert str(raised.value) == (
        f"{path} is osprey.facility.facility/3; this reader reads "
        "osprey.facility.facility/7 -- rebuild with osprey build"
    )


def test_a_render_whose_facility_file_is_v4_is_read_as_before(rendered, tmp_path: Path) -> None:
    _deployment, tree = rendered
    copy, document = _private_render(tree, tmp_path)
    write_facility_v4(copy / "build", document)

    assert RenderedTree.read(copy).facility == tree.facility


@pytest.mark.no_auth_seam
def test_the_backend_answers_its_state_route_on_a_logins_render(rendered, backend) -> None:
    deployment, _tree = rendered
    served = deployment.serve("operator")

    with served.environment():
        app = backend.create_app()
        with TestClient(app) as client:
            answer = client.get("/api/state", headers=served.headers())

    assert answer.status_code == 200, answer.text
    state = answer.json()
    assert (state["channel"], state["target"], state["error"]) == (CHANNEL, "va", None)
    assert isinstance(state["readback"], float)


def test_the_served_environment_is_the_containers_with_the_logins_render(rendered) -> None:
    deployment, tree = rendered
    served = deployment.serve("operator")

    assert served.env["OSPREY_APP_NAME"] == APP
    assert served.env["OSPREY_CONFIG"] == str(served.config_path)
    assert yaml.safe_load(Path(served.env["OSPREY_APP_CONFIG"]).read_text("utf-8")) == {
        "channel": CHANNEL
    }
    assert Path(served.env["OSPREY_CONTROL_CONTEXT_TREE"]) == served.control_tree
    assert served.control_tree.is_dir()
    assert served.launch_token and served.env[served.launch_token_env] == served.launch_token
    assert all("${" not in value for value in served.env.values())


@pytest.mark.no_auth_seam
def test_a_backend_without_a_credential_is_refused(rendered, backend) -> None:
    deployment, _tree = rendered
    served = deployment.serve("operator")

    with served.environment():
        with TestClient(backend.create_app()) as client:
            refused = client.get("/api/state")

    assert refused.status_code == 401


def test_the_environment_is_put_back_when_the_block_ends(rendered, monkeypatch) -> None:
    deployment, _tree = rendered
    monkeypatch.setenv("OSPREY_APP_NAME", "before")
    monkeypatch.delenv("OSPREY_CONTROL_CONTEXT_TREE", raising=False)
    served = deployment.serve("operator")

    with served.environment():
        assert os.environ["OSPREY_APP_NAME"] == APP

    assert os.environ["OSPREY_APP_NAME"] == "before"
    assert "OSPREY_CONTROL_CONTEXT_TREE" not in os.environ


# --- the login tiers a backend that drives the target judges an owner's write by ----------

SETTING_CHANNEL = "Q1:SP"


def _switch_asked(served: ServedTree, owner: str) -> None:
    """Put *owner*'s switch for the simulator at ``asked``, as the owner's session does."""
    from osprey_connectors import control_context

    record = control_context.ControlContext(
        target="va", generation=0, switch={"va": "asked"}, switch_epoch=1
    )
    control_context.write_json_atomic(served.record_path(owner), record.to_payload())
    control_context.invalidate_cache()


def _verdict(served: ServedTree, owner: str) -> WriteVerdict:
    """The verdict on *owner*'s write to the simulator, read as the backend reads it."""
    from osprey_connectors.config import get_config_value

    with served.environment():
        return write_verdict(get_config_value("control_system", {}), "va", owner=owner)


def test_the_served_config_is_the_logins_render_with_each_owner_at_its_ceiling(rendered) -> None:
    deployment, tree = rendered
    served = deployment.serve("operator")
    (owner,) = served.secrets

    assert served.tiers == {owner: "asked"}
    assert served.env["OSPREY_CONFIG"] == served.env["CONFIG_FILE"] == str(served.config_path)
    assert served.config_path.parent == tree.configs["operator"].parent
    config = yaml.safe_load(served.config_path.read_text("utf-8"))
    assert config["control_system"].pop("login_tiers") == {owner: "asked"}
    assert config == tree.config("operator")
    assert "login_tiers" not in tree.config("operator")["control_system"]


def test_the_owner_may_write_on_a_login_that_writes(rendered) -> None:
    deployment, _tree = rendered
    served = deployment.serve("operator")
    (owner,) = served.secrets
    _switch_asked(served, owner)

    verdict = _verdict(served, owner)

    assert (verdict.allowed, verdict.reason, verdict.position) == (True, None, "asked")


@pytest.mark.no_auth_seam
def test_the_backend_writes_as_the_owner_with_no_config_beside_the_kit(
    tmp_path: Path, app_source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.apps.sdk import LAUNCH_TOKEN_HEADER

    _importable(app_source, PACKAGE, monkeypatch)
    deployment = synthetic_deployment(
        tmp_path / "site",
        apps={APP: app_source},
        profile={"apps": {APP: {"config": {"channel": SETTING_CHANNEL}}}},
    )
    served = deployment.serve("operator")
    (owner,) = served.secrets
    _switch_asked(served, owner)

    with served.environment():
        backend = importlib.import_module(f"{PACKAGE}.server")
        with TestClient(backend.create_app()) as client:
            state = client.get("/api/state", headers=served.headers()).json()
            written = client.post(
                "/api/write",
                json={"value": 0.25, "target": state["target"], "readback": state["readback"]},
                headers={**served.headers(), LAUNCH_TOKEN_HEADER: served.launch_token},
            )
            after = client.get("/api/state", headers=served.headers()).json()

    assert written.status_code == 200, written.text
    assert after["readback"] == 0.25


def test_a_test_states_the_tier_an_owner_is_served_at(rendered) -> None:
    deployment, _tree = rendered
    (owner,) = deployment.serve("operator").secrets
    served = deployment.serve("operator", tiers={owner: "never"})
    _switch_asked(served, owner)

    verdict = _verdict(served, owner)

    assert served.tiers == {owner: "never"}
    assert (verdict.allowed, verdict.reason) == (False, "tier_never")


def test_an_owner_left_out_of_the_tiers_is_unknown_to_the_backend(rendered) -> None:
    deployment, _tree = rendered
    (owner,) = deployment.serve("operator").secrets
    served = deployment.serve("operator", tiers={owner: None})
    _switch_asked(served, owner)

    verdict = _verdict(served, owner)

    assert served.tiers == {}
    assert (verdict.allowed, verdict.reason) == (False, "owner_unknown")


def test_two_serves_of_one_login_keep_their_own_tiers(rendered) -> None:
    deployment, _tree = rendered
    writing = deployment.serve("operator")
    (owner,) = writing.secrets
    refused = deployment.serve("operator", tiers={owner: "never"})
    _switch_asked(writing, owner)

    assert writing.config_path != refused.config_path
    assert _verdict(writing, owner).allowed
    assert _verdict(refused, owner).reason == "tier_never"


def test_a_login_that_never_writes_serves_its_owner_at_never(rendered) -> None:
    deployment, _tree = rendered
    served = deployment.serve("viewer")
    (owner,) = served.secrets

    assert served.tiers == {owner: "never"}
    assert _verdict(served, owner).reason == "tier_never"


def test_a_tier_for_an_owner_the_grant_does_not_admit_is_refused(rendered) -> None:
    deployment, _tree = rendered

    with pytest.raises(KeyError, match="the panel's grant admits no owner 'nobody'"):
        deployment.serve("operator", tiers={"nobody": "asked"})


def test_a_tier_that_is_not_a_tier_word_is_refused(rendered) -> None:
    deployment, _tree = rendered
    (owner,) = deployment.serve("operator").secrets

    with pytest.raises(ValueError, match="'sometimes' is not a tier: never, asked, allowed"):
        deployment.serve("operator", tiers={owner: "sometimes"})


def test_a_login_the_deployment_does_not_have_is_named(rendered) -> None:
    deployment, _tree = rendered

    with pytest.raises(KeyError, match="no login 'admin'; the logins are operator, viewer"):
        deployment.serve("admin")


def test_the_facility_is_the_tree_the_caller_hands_in(tmp_path: Path, app_source: Path) -> None:
    tree = plain_tree()
    tree["records/channels.yaml"].append({"id": "EXTRA:RB"})

    rendered = _deployment(tmp_path, app_source, facility=tree).build()

    assert "EXTRA:RB" in {c["id"] for c in rendered.facility["channels"]}


def test_the_sdk_trees_lay_their_files_where_the_facility_tree_declares_them() -> None:
    from osprey.apps.sdk.testing import deck_tree, measured_tree, model, with_correctors, with_rf
    from osprey_facility import source_tree

    models = source_tree.path("models")
    decks = source_tree.path("decks")
    deck = deck_tree()
    measured = with_correctors(with_rf(measured_tree()))

    for tree in (deck, measured):
        assert {f"{decks}/sr.json", f"{decks}/line.json", models} <= set(tree)
        assert {record["name"]: record["deck"] for record in tree[models]} == {
            "SR": f"{decks}/sr.json",
            "LINE": f"{decks}/line.json",
        }
    assert model(deck, "SR") is deck[models][0]
    sr_measurement = measured[source_tree.keyed_file("measurement", "SR")]
    assert sr_measurement["instruments"]["rf"] == "RF:SP"
    assert sr_measurement["groups"]["hcor"] == "SR/HCM"
    assert source_tree.keyed_file("measurement", "LINE") in measured
    sr_wiring = {row["address"] for row in wired_channels(model(measured, "SR")["wiring"])}
    assert {"RF:SP", "SCOR:H:SP", "SCOR:V:SP"} <= sr_wiring


def test_a_failed_build_names_what_the_build_said(tmp_path: Path, app_source: Path) -> None:
    deployment = _deployment(tmp_path, app_source, logins={"operator": "sometimes"})

    with pytest.raises(AssertionError, match="osprey build failed"):
        deployment.build()


# --- the pytest plugin ----------------------------------------------------------------


def test_the_framework_declares_the_fixtures_as_a_pytest_plugin() -> None:
    (entry,) = [
        entry
        for entry in metadata.entry_points(group="pytest11")
        if entry.value == "osprey.apps.sdk.testing.pytest_plugin"
    ]

    assert entry.dist is not None and entry.dist.name == "osprey-framework"


def test_the_plugins_fixtures_make_and_build_a_deployment(
    synthetic_deployment, rendered_tree, app_source: Path
) -> None:
    first = synthetic_deployment(apps={APP: app_source})
    tree = rendered_tree(apps={APP: app_source}, logins={"viewer": "never"})

    assert isinstance(first, Deployment) and first.logins == ("operator",)
    assert isinstance(tree, RenderedTree) and set(tree.configs) == {"viewer"}
    assert tree.root != first.root


# --- the example on build-your-own-app ---------------------------------------------------

DOCS_PAGE = Path(__file__).resolve().parents[2] / "docs/source/how-to/apps/build-your-own-app.rst"


def _python_blocks(page: Path) -> list[str]:
    """Each ``code-block:: python`` of an RST page, dedented."""
    blocks: list[str] = []
    for chunk in page.read_text(encoding="utf-8").split(".. code-block:: python\n")[1:]:
        lines: list[str] = []
        for line in chunk.splitlines():
            if line and not line.startswith("   "):
                break
            lines.append(line[3:])
        blocks.append("\n".join(lines).strip("\n") + "\n")
    return blocks


@pytest.mark.no_auth_seam
def test_the_docs_examples_run_against_a_scaffold_copy(
    synthetic_deployment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_dir = _new_app(tmp_path, "corrector-trim")
    _importable(app_dir, "corrector_trim", monkeypatch)
    namespace: dict[str, Any] = {"__file__": str(app_dir / "tests" / "test_backend.py")}

    examples = [b for b in _python_blocks(DOCS_PAGE) if "synthetic_deployment" in b]

    for example in examples:
        exec(compile(example, str(DOCS_PAGE), "exec"), namespace)
    tests = [name for name in namespace if name.startswith("test_")]
    assert tests == [
        "test_state_reads_the_configured_channel",
        "test_a_write_is_refused_for_an_owner_at_never",
    ]
    for name in tests:
        namespace[name](synthetic_deployment)


# --- a deployment's own measurement kind, through the same fixture -----------------------

# The kind's package, the tree that lists it and the wheel stand-in are the ones
# ``tests/facility/test_fixture_kind_deployment.py`` builds; only the route differs.


@pytest.fixture
def kind_installed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The kind's package on the path for the test, its entry points read afresh around it."""
    from osprey.deployment import wheel_build

    read_entry_points_afresh()
    install(monkeypatch, PACKAGE_DIR)
    monkeypatch.setattr(wheel_build, "_build_wheel", fake_wheel)
    yield
    read_entry_points_afresh()


@pytest.mark.usefixtures("kind_installed")
def test_a_deployments_kind_is_built_through_the_fixture(tmp_path: Path) -> None:
    deployment = synthetic_deployment(
        tmp_path / "site",
        apps={},
        facility=fixture_tree(),
        profile={"dependencies": [SOURCE]},
    )
    source = deployment.root / SOURCE
    shutil.copytree(
        PACKAGE_DIR / "fixture_kind_deployment",
        source / "fixture_kind_deployment",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (source / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")

    rendered = deployment.build()

    sr = rendered.facts["measurement_models"]["SR"]
    assert set(sr["kinds"]) == {"trm", KIND}
    assert sr["kinds"][KIND]["facts"] == FACTS
    assert KIND in rendered.facts["measurement_kinds"]


def test_a_declared_corpus_is_bound_and_served_as_the_host_directory(
    rendered_tree, tmp_path: Path
) -> None:
    """A real build of an application that lists a corpus, read through ``serve``."""
    from osprey.apps.sdk import corpus

    source = _new_app(tmp_path, APP)
    manifest = yaml.safe_load((source / "app.yml").read_text(encoding="utf-8"))
    manifest["containers"][APP]["corpora"] = ["procedures"]
    (source / "app.yml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    documents = tmp_path / "procedures"
    documents.mkdir()
    (documents / "bakeout.md").write_text("# Bakeout\n", encoding="utf-8")
    qmd = {"corpora": [{"name": "procedures", "source": str(documents)}]}

    tree = rendered_tree(apps={APP: source}, profile={"config": {"services": {"qmd": qmd}}})
    compose = yaml.safe_load(
        (tree.root / "build" / "services" / APP / "docker-compose.yml").read_text(encoding="utf-8")
    )["services"][APP]
    served = tree.serve("operator")

    assert f"{documents}:/osprey/corpora/procedures:ro" in compose["volumes"]
    assert compose["environment"]["OSPREY_APP_CORPORA"] == "procedures=/osprey/corpora/procedures"
    assert compose["environment"]["OSPREY_QMD_PROCEDURES_URL"].startswith("http://")
    with served.environment():
        assert (corpus("procedures").path / "bakeout.md").read_text() == "# Bakeout\n"
