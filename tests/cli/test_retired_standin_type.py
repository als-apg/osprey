"""The stand-in's connector type is ``standin``; ``live_standin`` is refused.

The type, its connector block ``control_system.connector.standin``, its service
``services.standin`` and the simulator instance it runs as all carry the target's
own name. A container's environment that says ``live_standin`` is refused, naming
``standin``; the ``osprey set`` line that does is tested in
``test_retired_mock_spellings.py``.
"""

from __future__ import annotations

import pytest


def test_the_simulator_refuses_the_retired_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    from osprey.services.virtual_accelerator import entrypoint

    monkeypatch.setenv("VA_INSTANCE", "live_standin")
    with pytest.raises(SystemExit) as caught:
        entrypoint._resolve_instance()

    assert "VA_INSTANCE=live_standin is now VA_INSTANCE=standin" in str(caught.value)
    assert "osprey build" in str(caught.value)
