"""The stand-in's connector type is ``standin``; ``live_standin`` is refused.

The type, its connector block ``control_system.connector.standin``, its service
``services.standin`` and the simulator instance it runs as all carry the target's
own name. An ``osprey set`` line or a container's environment that says
``live_standin`` is refused, naming ``standin``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.set_cmd import set as set_command

#: What the refusal names.
NEW_SPELLING = "the stand-in's connector type is `standin`"


@pytest.mark.parametrize(
    "pair", ["connector=live_standin", "config.control_system.type=live_standin"]
)
def test_osprey_set_refuses_the_retired_type_before_writing(tmp_path: Path, pair: str) -> None:
    profile = tmp_path / "profile.yml"
    profile.write_text("name: x\n", encoding="utf-8")

    result = CliRunner().invoke(set_command, ["--repo", str(tmp_path), pair])

    assert result.exit_code != 0
    assert NEW_SPELLING in result.output
    assert profile.read_text(encoding="utf-8") == "name: x\n"


def test_the_simulator_refuses_the_retired_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    from osprey.services.virtual_accelerator import entrypoint

    monkeypatch.setenv("VA_INSTANCE", "live_standin")
    with pytest.raises(SystemExit) as caught:
        entrypoint._resolve_instance()

    assert "VA_INSTANCE=live_standin is now VA_INSTANCE=standin" in str(caught.value)
    assert "osprey build" in str(caught.value)
