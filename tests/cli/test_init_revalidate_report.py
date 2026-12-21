"""What ``osprey init --revalidate`` prints for a rewrite, and under which header.

The rewrite itself is stubbed: these tests pin the report, given a result.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli import init_revalidate
from osprey.cli.init_cmd import init
from osprey.cli.init_revalidate import RevalidateResult

_POLICY_LINE = "profile.yml: `approval.tools.channel_write` dropped: the write switch decides"
_RECORDED = "Recorded what the presets produce today"


def _report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: RevalidateResult) -> str:
    (tmp_path / "profile.yml").write_text("name: x\n", encoding="utf-8")
    monkeypatch.setattr(init_revalidate, "revalidate_repo", lambda *_a, **_k: result)
    printed = CliRunner().invoke(init, [str(tmp_path), "--revalidate"], catch_exceptions=False)
    assert printed.exit_code == 0, printed.output
    return printed.output


def test_a_dropped_approval_policy_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = RevalidateResult(changed=["profile.yml"], retired_policies=[_POLICY_LINE])

    printed = _report(tmp_path, monkeypatch, result)

    assert _POLICY_LINE in printed


def test_the_saved_copy_line_does_not_sit_under_the_left_for_you_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = RevalidateResult(
        changed=["profile.yml"],
        left_for_you=["profile.yml: web_panels gained ariel"],
        saved_copy=True,
    )

    printed = _report(tmp_path, monkeypatch, result)

    assert _RECORDED in printed
    assert printed.index(_RECORDED) < printed.index("Preset changes left for you")
