"""``osprey app check``: what the build checks, the import boundary, and the JS halves."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

import osprey
from osprey.cli.app_cmd import app
from osprey.interfaces.design_system.panels.page_ready import READY_IMPORT, WRITER_TAG
from osprey.interfaces.design_system.panels.validator import refusing, validate_entry
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from tests._scoped_stdlib import scoped
from tests.apps import _installed
from tests.apps._contract import CONTRACT
from tests.apps._installed import DIST, MODULE, NAME, entry_point
from tests.cli._lifecycle_build import invoke_build

FIXTURE_APP = Path(__file__).parents[1] / "apps" / "fixtures" / "js_check_app"
LOADER_IMPORT = "from osprey.apps.loader import load\n"


def _check(runner: CliRunner, repo: Path) -> Result:
    return runner.invoke(app, ["check", "--repo", str(repo)])


def _list(repo: Path, *names: str) -> None:
    profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    profile["apps"] = {name: {} for name in names}
    (repo / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")


def _write(app_dir: Path, relative: str, text: str) -> None:
    path = app_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _manifest(name: str) -> str:
    return (
        f"contract: {CONTRACT}\n"
        f"name: {name}\n"
        f"containers:\n  {name}-service:\n    runtime: osprey\n"
        "    command: [python, -m, server]\n    health: /health\n"
    )


def _stamp_current(repo: Path) -> None:
    """Stamp both rows at the formats this release reads, so no format notice prints."""
    write_deployment_stamp(repo, current_deployment_format(), release=None)
    write_facility_stamp(repo / "facility", current_facility_format())


def _no_applications(repo: Path) -> None:
    """Take the preset's shipped application out: no ``apps/`` directory, nothing listed."""
    shutil.rmtree(repo / "apps", ignore_errors=True)
    _list(repo)


def _app(repo: Path) -> Path:
    """One listed application, its manifest valid and nothing else in its directory."""
    app_dir = repo / "apps" / "knob"
    _write(app_dir, "app.yml", _manifest("knob"))
    _list(repo, "knob")
    return app_dir


# --- what the build checks ------------------------------------------------------


def test_with_no_apps_directory_there_is_nothing_to_check(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _no_applications(lifecycle_repo)
    _stamp_current(lifecycle_repo)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) == 1
    assert "Nothing to check" in result.output


def test_an_unlisted_directory_is_reported_and_left_unchecked(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _no_applications(lifecycle_repo)
    _stamp_current(lifecycle_repo)
    unlisted = lifecycle_repo / "apps" / "helper"
    unlisted.mkdir(parents=True)
    (unlisted / "app.yml").write_text("name: [\n", encoding="utf-8")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "apps/helper/ not checked: the apps: block of profile.yml does not name it"
    ]


def test_a_violation_reads_as_the_build_prints_it(
    runner: CliRunner, lifecycle_repo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(lifecycle_repo / "apps" / "phoebus", "app.yml", _manifest("phoebus"))
    _write(lifecycle_repo / "apps" / "ariel", "app.yml", _manifest("ariel"))
    _list(lifecycle_repo, "phoebus", "ariel")

    result = _check(runner, lifecycle_repo)
    built = invoke_build(lifecycle_repo)

    assert result.exit_code == 1
    assert built.exit_code != 0
    lines = [line for line in result.output.splitlines() if line.endswith("]")]
    assert len(lines) == 2
    for line, app_name in zip(lines, ("ariel", "phoebus"), strict=True):
        text, _, rule = line.rpartition(" [")
        assert f"apps/{app_name}/app.yml: name:" in text
        assert rule == "reserved_name]"
        assert text in built.output + caplog.text


def test_a_schema_error_in_app_yml_reads_as_a_violation_the_build_prints_too(
    runner: CliRunner, lifecycle_repo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "app.yml", _manifest("knob") + "colour: blue\n")

    result = _check(runner, lifecycle_repo)
    built = invoke_build(lifecycle_repo)

    assert result.exit_code == 1, result.output
    assert "does not resolve" not in result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("]")]
    text, _, rule = line.rpartition(" [")
    assert text.startswith("apps/knob/app.yml: colour: ")
    assert rule == "extra_forbidden]"
    assert "1 violation(s)." in result.output
    assert built.exit_code != 0
    assert line in built.output + caplog.text
    assert "1 violation(s)." in built.output + caplog.text


def test_a_schema_error_beside_a_profile_error_reports_both(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "app.yml", _manifest("knob") + "colour: blue\n")
    profile = yaml.safe_load((lifecycle_repo / "profile.yml").read_text(encoding="utf-8"))
    profile["channel_finder_mode"] = "bogus"
    (lifecycle_repo / "profile.yml").write_text(
        yaml.safe_dump(profile, sort_keys=False), encoding="utf-8"
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    assert "The profile does not resolve." in result.output
    assert "channel_finder_mode" in result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("]")]
    assert line.startswith("apps/knob/app.yml: colour: ")
    assert line.endswith(" [extra_forbidden]")
    assert "1 violation(s)." in result.output


def test_a_hooks_key_is_refused_saying_what_to_declare(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "app.yml", _manifest("knob") + "hooks:\n  PreToolUse: []\n")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    assert "apps/knob/app.yml: hooks: apps ship no hook code" in result.output
    assert "`tools.approval` for a write" in result.output


def test_a_hooks_directory_is_refused_with_its_rule(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "hooks/x.py", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[no_hooks]")]
    assert line.startswith("apps/knob: hooks: apps ship no hook code")


def test_a_requirement_only_an_unlisted_directory_holds_is_reported(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _write(lifecycle_repo / "apps" / "helper", "pyproject.toml", '[project]\nname = "lab-helper"\n')
    profile = yaml.safe_load((lifecycle_repo / "profile.yml").read_text(encoding="utf-8"))
    profile["dependencies"] = ["lab-helper"]
    (lifecycle_repo / "profile.yml").write_text(yaml.safe_dump(profile), encoding="utf-8")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "./apps/helper" in result.output
    assert "[shadowed_package]" in result.output


def test_an_environment_package_only_an_unlisted_directory_holds_is_reported(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _write(lifecycle_repo / "apps" / "helper", "pyproject.toml", '[project]\nname = "lab-helper"\n')
    profile = yaml.safe_load((lifecycle_repo / "profile.yml").read_text(encoding="utf-8"))
    profile.setdefault("environment", {})["packages"] = ["lab-helper"]
    (lifecycle_repo / "profile.yml").write_text(yaml.safe_dump(profile), encoding="utf-8")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "environment.packages.0" in result.output
    assert "[shadowed_package]" in result.output


def test_a_profile_that_does_not_resolve_is_named(runner: CliRunner, lifecycle_repo: Path) -> None:
    (lifecycle_repo / "profile.yml").write_text("config: [\n", encoding="utf-8")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "does not resolve" in result.output


def test_a_directory_outside_any_repo_is_refused(runner: CliRunner, tmp_path: Path) -> None:
    result = _check(runner, tmp_path)

    assert result.exit_code == 1
    assert "No OSPREY deployment repo" in result.output


# --- the import boundary --------------------------------------------------------


def test_only_an_applications_packages_face_the_boundary(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "knob_app/__init__.py", "")
    _write(app_dir, "knob_app/server.py", "from osprey.apps.sdk import serve_tools\n")
    _write(app_dir, ".venv/site-packages/x.py", LOADER_IMPORT)
    _write(app_dir, "tests/helper.py", LOADER_IMPORT)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


def test_a_refused_import_in_a_package_names_its_module(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "knob_app/__init__.py", "")
    _write(app_dir, "knob_app/server.py", LOADER_IMPORT)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "apps/knob/knob_app/server.py:1: osprey.apps.loader.load:" in result.output
    assert "[import_boundary]" in result.output


def test_an_application_with_no_package_passes_the_boundary_saying_so(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _app(lifecycle_repo)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert "apps/knob/: no Python package" in result.output


# --- the panel's design-system styling ------------------------------------------


PENDING = '<html data-page-ready="pending">'
#: An inline module that sets the page-ready mark.
INLINE_MARK = (
    '<script type="module">import { markPageReady } from '
    "'/design-system/js/page-ready.js'; markPageReady();</script>"
)


#: The theme boot script every panel page loads first.
BOOT_SCRIPT = '<script src="/design-system/js/theme-boot.js"></script>\n'
#: The shared web-font sheet every panel page links.
FONT_LINK = '<link rel="stylesheet" href="/static/fonts/fonts.css">\n'


def _page(
    *sheets: str,
    body: str = '<main class="osprey-card knob"></main>',
    html: str = PENDING,
    head: str = INLINE_MARK,
    fonts: bool = True,
    writer: bool = True,
) -> str:
    links = "".join(f'<link rel="stylesheet" href="/design-system/css/{s}">\n' for s in sheets)
    font = FONT_LINK if fonts else ""
    first = f"{WRITER_TAG}\n" if writer else ""
    return (
        f"{html}\n<head>\n{BOOT_SCRIPT}{first}{links}{font}{head}</head>\n"
        f"<body>{body}</body>\n</html>\n"
    )


STYLED_PAGE = _page("tokens.css", "base.css", "primitives.css")


def _panel(repo: Path, page: str = STYLED_PAGE) -> Path:
    app_dir = _app(repo)
    _write(app_dir, "panel/index.html", page)
    _write(app_dir, "panel/panel.css", ".knob { display: grid; }\n")
    return app_dir


def test_a_panel_on_the_design_system_passes(runner: CliRunner, lifecycle_repo: Path) -> None:
    _panel(lifecycle_repo)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


def test_a_panel_missing_a_design_system_sheet_fails_naming_it(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _panel(lifecycle_repo, _page("tokens.css", "base.css", "panel.css"))

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert (
        "apps/knob/panel/index.html: entry HTML must link /design-system/css/primitives.css"
        in result.output
    )
    assert result.output.count("[missing_design_system_link]") == 1


def test_an_app_panel_without_the_font_sheet_is_refused(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _panel(lifecycle_repo, _page("tokens.css", "base.css", "primitives.css", fonts=False))

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    [line] = [line for line in result.output.splitlines() if "[missing_font_link]" in line]
    assert line.endswith("[missing_font_link]")
    assert "apps/knob/panel/index.html" in line


def test_a_class_with_no_rule_is_reported_naming_it_and_its_file(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    styled = ("tokens.css", "base.css", "primitives.css")
    _panel(lifecycle_repo, _page(*styled, body='<p class="knob-dial"></p>'))

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    [line] = [line for line in result.output.splitlines() if "undefined_class" in line]
    assert "apps/knob/panel/index.html: " in line
    assert line.endswith("class knob-dial [undefined_class: report]")
    assert "✓ 1 application(s) pass." in result.output
    assert "violation(s)" not in result.output


def test_a_refusing_finding_beside_a_reported_one_fails_and_counts_only_the_refusing_one(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    page = _page(
        "tokens.css", "base.css", "primitives.css", fonts=False, body='<p class="knob-dial"></p>'
    )
    _panel(lifecycle_repo, page)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    lines = result.output.splitlines()
    assert any(line.endswith("[missing_font_link]") for line in lines)
    assert any(line.endswith("[undefined_class: report]") for line in lines)
    assert lines[-1].endswith(" 1 violation(s).")


def test_app_check_holds_no_class_rule_of_its_own() -> None:
    import inspect

    from osprey.cli import app_cmd

    for name in (
        "_defined_classes",
        "_used_classes",
        "_stylesheet_links",
        "_CSS_CLASS",
        "_JS_CLASS",
    ):
        assert not hasattr(app_cmd, name), name
    assert "undefined_class" not in inspect.getsource(app_cmd)


_VERDICT_PANELS = {
    "reference": Path(osprey.__file__).parent / "interfaces/design_system/panels/reference",
    "scaffold-app": Path(osprey.__file__).parent / "apps/scaffold-app/panel",
}


@pytest.mark.usefixtures("js")
@pytest.mark.parametrize("source", list(_VERDICT_PANELS.values()), ids=list(_VERDICT_PANELS))
def test_app_check_and_the_panel_validator_give_one_verdict(
    runner: CliRunner, lifecycle_repo: Path, source: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    panel_dir = app_dir / "panel"
    shutil.copytree(source, panel_dir)
    findings = validate_entry(panel_dir / "index.html", panel_dir)

    result = _check(runner, lifecycle_repo)

    assert (result.exit_code == 1) == bool(refusing(findings)), result.output
    for finding in findings:
        assert finding.message in result.output


def test_a_class_a_style_block_of_the_page_defines_passes(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    page = _page("tokens.css", "base.css", "primitives.css", body='<p class="knob-dial"></p>')
    page = page.replace("</head>", "<style>.knob-dial { display: grid; }</style>\n</head>")
    _write(app_dir, "panel/index.html", page)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


def test_the_reference_panel_passes_as_an_applications_panel(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    from osprey.interfaces.design_system import panels

    app_dir = _app(lifecycle_repo)
    shutil.copytree(Path(panels.__file__).parent / "reference", app_dir / "panel")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


def _skill_head() -> str:
    """The first ``html`` block after the panel skill's Step 1 heading."""
    skill = Path(__file__).parents[2] / "plugins" / "osprey" / "skills" / "panel" / "SKILL.md"
    step_one = skill.read_text(encoding="utf-8").split("\n## Step 1", 1)[1]
    return step_one.split("```html\n", 1)[1].split("\n```", 1)[0] + "\n"


def test_the_panel_skills_head_passes_as_an_applications_panel(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "panel/index.html", _skill_head())

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


@pytest.mark.usefixtures("js")
def test_classes_the_panel_js_sets_need_a_rule_and_classes_it_only_reads_do_not(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _panel(lifecycle_repo)
    _write(
        app_dir,
        "panel/main.js",
        "// node.className = 'commented';\n"
        "node.className = 'knob';\n"
        "node.classList.toggle('knob-on', on);\n"
        "const row = make('tr', { class: 'osprey-card knob-row' });\n"
        'host.innerHTML = `<span class="knob-unit">${unit}</span>`;\n'
        "if (node.classList.contains('knob-hook')) node.classList.remove('knob-stale');\n",
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert (
        "apps/knob/panel/main.js: no rule in the panel's or the linked design-system "
        "stylesheets for class knob-on, knob-row, knob-unit [undefined_class: report]"
    ) in result.output


# --- the panel's page-ready mark ------------------------------------------------


@pytest.mark.usefixtures("js")
def test_a_panel_whose_script_marks_it_ready_passes(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _panel(
        lifecycle_repo,
        _page(
            "tokens.css",
            "base.css",
            "primitives.css",
            head='<script type="module" src="main.js"></script>',
        ),
    )
    _write(
        app_dir, "panel/main.js", READY_IMPORT + "\nvoid load().finally(() => markPageReady());\n"
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


@pytest.mark.usefixtures("js")
def test_a_panel_whose_scripts_never_mark_it_ready_is_refused_with_the_line_to_add(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _panel(
        lifecycle_repo,
        _page(
            "tokens.css",
            "base.css",
            "primitives.css",
            head='<script type="module" src="main.js"></script>',
        ),
    )
    _write(app_dir, "panel/main.js", "// " + READY_IMPORT + "\nvoid load();\n")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "apps/knob/panel/index.html: " in result.output
    assert READY_IMPORT.strip() in result.output
    assert result.output.count("[page_ready]") == 1


def test_a_panel_that_does_not_load_the_writer_first_is_refused(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _panel(lifecycle_repo, _page("tokens.css", "base.css", "primitives.css", writer=False))

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[page_ready]")]
    assert "page-ready.js" in line


def test_a_panel_with_no_script_is_refused(runner: CliRunner, lifecycle_repo: Path) -> None:
    _panel(
        lifecycle_repo, _page("tokens.css", "base.css", "primitives.css", html="<html>", head="")
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "[page_ready]" in result.output


def test_a_panel_that_marks_itself_without_pending_is_refused(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _panel(
        lifecycle_repo,
        _page("tokens.css", "base.css", "primitives.css", html="<html>", head=INLINE_MARK),
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[page_ready]")]
    assert "pending" in line


@pytest.mark.usefixtures("js")
def test_a_panel_whose_marking_script_index_html_never_loads_is_refused(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    app_dir = _panel(lifecycle_repo, _page("tokens.css", "base.css", "primitives.css", head=""))
    _write(
        app_dir, "panel/main.js", READY_IMPORT + "\nvoid load().finally(() => markPageReady());\n"
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[page_ready]")]
    assert "never sets the page-ready mark" in line


def test_a_panel_marked_true_in_its_markup_is_refused(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _panel(
        lifecycle_repo,
        _page(
            "tokens.css",
            "base.css",
            "primitives.css",
            html='<html data-page-ready="true">',
            head="",
        ),
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[page_ready]")]
    assert 'data-page-ready="true"' in line


# --- an installed application, checked from its origin -------------------------


def _installed_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> Path:
    """The fixture application, copied to a site directory with *files* added, installed.

    *files* maps a path under the package to its text.
    """
    site = tmp_path / "site"
    package = site / MODULE
    shutil.copytree(_installed.DIRECTORY, package)
    for relative, text in files.items():
        _write(package, relative, text)
    _installed.install(monkeypatch, entry_point())
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return package


def test_a_deployment_apps_output_is_unchanged_with_nothing_installed(
    runner: CliRunner, lifecycle_repo: Path
) -> None:
    _app(lifecycle_repo)
    _stamp_current(lifecycle_repo)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "apps/knob/: no Python package, no import boundary to check",
        "✓ 1 application(s) pass.",
    ]


def test_an_installed_app_is_checked_from_its_origin(
    runner: CliRunner, lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app(lifecycle_repo)
    _installed.install(monkeypatch)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    _list(lifecycle_repo, "knob", NAME)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "✓ 2 application(s) pass (1 in apps/, 1 installed)."


def test_a_refused_import_in_an_installed_app_names_its_distribution(
    runner: CliRunner,
    lifecycle_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _installed_copy(tmp_path, monkeypatch, {"leak.py": "\nfrom osprey.registry import mcp\n"})
    _list(lifecycle_repo, NAME)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("[import_boundary]")]
    assert line.startswith(f"{DIST}:{MODULE}/leak.py:2: osprey.registry.mcp: ")


def test_an_installed_apps_import_of_itself_is_its_own(
    runner: CliRunner,
    lifecycle_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _installed_copy(tmp_path, monkeypatch, {"own.py": f"from {MODULE}.tools import read_fixture\n"})
    _list(lifecycle_repo, NAME)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output


def test_an_installed_panel_without_the_ready_mark_names_its_distribution(
    runner: CliRunner,
    lifecycle_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _installed_copy(
        tmp_path,
        monkeypatch,
        {
            "panel/index.html": _page(
                "tokens.css",
                "base.css",
                "primitives.css",
                body="<main></main>",
                html="<html>",
                head="",
            )
        },
    )
    _list(lifecycle_repo, NAME)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1, result.output
    [line] = [line for line in result.output.splitlines() if line.endswith("]")]
    assert line.startswith(f"{DIST}:{MODULE}/panel/index.html: never sets the page-ready mark")
    assert line.endswith("[page_ready]")


# --- the JS halves, with a stubbed runner ---------------------------------------


class _Js:
    """Stands in for Node: records every command and answers with a set status."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], Path, dict[str, str]]] = []
        self.status: dict[str, int] = {}

    def run(self, argv: Any, cwd: Path, env: Any) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        tool = Path(argv[0]).name
        self.calls.append((argv, cwd, dict(env)))
        status = self.status.get(tool, 0)
        return subprocess.CompletedProcess(argv, status, f"{tool} said no\n" if status else "", "")

    @property
    def tools(self) -> list[str]:
        return [Path(argv[0]).name for argv, _cwd, _env in self.calls]

    def call(self, tool: str) -> tuple[list[str], Path, dict[str, str]]:
        return next(c for c in self.calls if Path(c[0][0]).name == tool)


@pytest.fixture
def js(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Js:
    stub = _Js()
    monkeypatch.setattr("osprey.cli.app_cmd._run", stub.run)
    scoped(monkeypatch, "osprey.cli.app_cmd", "shutil", which=lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return stub


@pytest.mark.parametrize("node", [True, False], ids=["node present", "node absent"])
def test_an_application_with_no_js_runs_no_js_tool(
    runner: CliRunner, lifecycle_repo: Path, js: _Js, monkeypatch: pytest.MonkeyPatch, node: bool
) -> None:
    if not node:
        scoped(monkeypatch, "osprey.cli.app_cmd", "shutil", which=lambda _name: None)
    app_dir = _panel(lifecycle_repo)
    _write(app_dir, "tests/test_server.py", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.calls == []


def test_panel_js_with_no_node_fails_naming_node(
    runner: CliRunner, lifecycle_repo: Path, js: _Js, monkeypatch: pytest.MonkeyPatch
) -> None:
    scoped(monkeypatch, "osprey.cli.app_cmd", "shutil", which=lambda _name: None)
    _write(_app(lifecycle_repo), "panel/main.js", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "Node required" in result.output
    assert "[node_required]" in result.output
    assert js.calls == []


def test_panel_js_alone_runs_eslint_alone_over_what_the_application_wrote(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "panel/main.js", "")
    _write(app_dir, "panel/lib/util.mjs", "")
    _write(app_dir, "panel/lib/chart.min.js", "")
    _write(app_dir, "panel/vendor/plot.js", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.tools == ["npm", "eslint"]
    argv, cwd, _env = js.call("eslint")
    assert cwd == app_dir
    assert argv[-2:] == ["panel/lib/util.mjs", "panel/main.js"]


def test_a_panel_of_fetched_js_only_runs_no_js_tool(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "panel/vendor/plot.js", "")
    _write(app_dir, "panel/fetched.js", "")
    fetched = f"vendor:\n- url: https://example.org/f.js\n  into: panel/fetched.js\n  sha256: {'a' * 64}\n"
    _write(app_dir, "app.yml", _manifest("knob") + fetched)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.calls == []


def test_a_js_test_alone_runs_vitest_alone_from_the_applications_directory(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "tests/deep/main.test.mjs", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.tools == ["npm", "vitest"]
    argv, cwd, env = js.call("vitest")
    assert cwd == app_dir
    assert argv[1] == "run"
    design_system = Path(env["OSPREY_DESIGN_SYSTEM_JS"])
    assert (design_system / "dom.js").is_file()


def test_the_js_tools_never_see_a_secret_of_the_parent_environment(
    runner: CliRunner,
    lifecycle_repo: Path,
    js: _Js,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-parent")
    monkeypatch.setenv("LAB_TOKEN", "parent-token")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:3128")
    monkeypatch.setenv("UV_PUBLISH_TOKEN", "pypi-parent")
    monkeypatch.setenv("UV_INDEX_URL", "https://user:parent@index.example.org/simple")
    monkeypatch.setenv("PIP_INDEX_URL", "https://user:parent@index.example.org/simple")
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "panel/main.js", "")
    _write(app_dir, "tests/main.test.js", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    for tool in ("eslint", "vitest"):
        _argv, _cwd, env = js.call(tool)
        assert {
            "ANTHROPIC_API_KEY",
            "LAB_TOKEN",
            "HTTPS_PROXY",
            "UV_PUBLISH_TOKEN",
            "UV_INDEX_URL",
            "PIP_INDEX_URL",
        }.isdisjoint(env)
        assert env["PATH"] == os.environ["PATH"]
    _argv, _cwd, npm_env = js.call("npm")
    assert npm_env["HTTPS_PROXY"] == "http://proxy.example.org:3128"


def test_a_js_file_in_tests_that_matches_no_glob_runs_no_vitest(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    _write(_app(lifecycle_repo), "tests/helper.js", "")

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.calls == []


@pytest.mark.parametrize("tool", ["eslint", "vitest"])
def test_a_js_tool_that_fails_is_reported_with_its_output(
    runner: CliRunner, lifecycle_repo: Path, js: _Js, tool: str
) -> None:
    app_dir = _app(lifecycle_repo)
    _write(app_dir, "panel/main.js", "")
    _write(app_dir, "tests/main.test.js", "")
    js.status[tool] = 1

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert js.tools == ["npm", "eslint", "vitest"]
    assert f"apps/knob: {tool} exited 1:" in result.output
    assert f"{tool} said no" in result.output


def test_a_toolchain_that_cannot_be_fetched_is_named(
    runner: CliRunner, lifecycle_repo: Path, js: _Js, tmp_path: Path
) -> None:
    _write(_app(lifecycle_repo), "panel/main.js", "")
    js.status["npm"] = 1

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "cannot be fetched" in result.output
    assert "[js_toolchain]" in result.output
    assert js.tools == ["npm"]
    assert list((tmp_path / "cache" / "osprey" / "js_check").iterdir()) == []


def test_a_cached_toolchain_runs_without_fetching(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    _write(_app(lifecycle_repo), "panel/main.js", "")
    assert _check(runner, lifecycle_repo).exit_code == 0
    js.calls.clear()
    js.status["npm"] = 1

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert js.tools == ["eslint"]


def test_a_cached_toolchain_is_installed_beside_its_configs(
    runner: CliRunner, lifecycle_repo: Path, js: _Js
) -> None:
    _write(_app(lifecycle_repo), "panel/main.js", "")

    assert _check(runner, lifecycle_repo).exit_code == 0

    _argv, staging, _env = js.calls[0]
    assert js.calls[0][0][:2] == ["npm", "ci"]
    config = Path(js.call("eslint")[0][js.call("eslint")[0].index("--config") + 1])
    assert config.parent != staging
    assert sorted(path.name for path in config.parent.iterdir()) == [
        "eslint.config.js",
        "package-lock.json",
        "package.json",
        "vitest.config.js",
        "vitest.setup.mjs",
    ]


# --- the JS halves, for real ----------------------------------------------------


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.skipif(
    os.environ.get("OSPREY_JS_CHECK") != "1", reason="fetches a JS toolchain: OSPREY_JS_CHECK=1"
)
def test_the_pinned_toolchain_runs_over_a_fixture_app(
    runner: CliRunner,
    lifecycle_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    app_dir = lifecycle_repo / "apps" / "js-check-app"
    shutil.copytree(FIXTURE_APP, app_dir)
    _list(lifecycle_repo, "js-check-app")
    before = _tree(app_dir)

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert _tree(app_dir) == before

    source = app_dir / "panel" / "readout.js"
    source.write_text(source.read_text(encoding="utf-8") + "var loose = 1;\n", encoding="utf-8")
    source_test = app_dir / "tests" / "readout.test.mjs"
    source_test.write_text(
        source_test.read_text(encoding="utf-8").replace(
            "'42');\n    expect(l", "'43');\n    expect(l"
        ),
        encoding="utf-8",
    )

    result = _check(runner, lifecycle_repo)

    assert result.exit_code == 1
    assert "[eslint]" in result.output
    assert "no-var" in result.output
    assert "[vitest]" in result.output
