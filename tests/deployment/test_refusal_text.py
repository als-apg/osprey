"""A deployment refusal's own text is the whole refusal: the head, then the fix line.

A pytest report, a log line and an ``f"{exc}"`` read ``str(exc)`` and nothing
else, so the fix line has to be in it. The CLI formats the same fields through
its own renderer and never prints ``str(exc)``, which is why the glyph here is
pinned to the CLI's.
"""

from __future__ import annotations

from osprey.cli.output import _REMEDY_GLYPH
from osprey.deployment import errors
from osprey.deployment.errors import (
    DeploymentPreconditionError,
    DeployStepFailedError,
    DevModeUnavailableError,
    UnmetPreconditionsError,
)


def test_str_is_the_head_then_the_fix_line():
    exc = DeploymentPreconditionError("writes armed without limits", "add limits.yaml")

    assert exc.head == "This deployment cannot proceed: writes armed without limits"
    assert str(exc) == f"{exc.head}\n→ add limits.yaml"


def test_an_empty_remedy_adds_no_fix_line():
    exc = UnmetPreconditionsError([("the port is taken", ""), ("no key", "set KEY")])

    assert str(exc) == exc.head
    assert str(exc) == f"{exc.summary}: {exc.reason}"


def test_a_multi_line_remedy_is_kept_verbatim():
    remedy = "Fix the build error below, then re-run:\n\nERR: boom\n  at line 3"
    exc = DevModeUnavailableError(
        "building a wheel from the local osprey checkout at /src failed", remedy
    )

    assert str(exc) == (
        "--dev cannot be honored: building a wheel from the local osprey checkout at /src failed"
        f"\n→ {remedy}"
    )


def test_the_fix_line_wears_the_cli_glyph():
    exc = DeploymentPreconditionError("reason", "remedy")

    assert errors._REMEDY_GLYPH == _REMEDY_GLYPH
    assert str(exc).splitlines()[-1] == f"{_REMEDY_GLYPH} remedy"


def test_a_failed_step_reads_with_its_fix_line():
    exc = DeployStepFailedError("Seeding the graph store", "Java heap space", "Run it again.")

    assert str(exc) == "Seeding the graph store failed: Java heap space\n→ Run it again."
