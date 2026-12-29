"""The admin gate: one refusal for every route only the admin login may reach.

``web.config_panel.enabled`` marks the admin login. On that login an operator
sees and moves the safety switches and reads the audit list; on every other
login those routes refuse. The routes that need the admin tier call
:func:`_require_config_panel` first, so there is one switch and one wording for
all of them, and nothing to drift.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from osprey.interfaces.web_terminal.config_view import unreadable_config_refusal


def _require_config_panel(request: Request) -> None:
    """Refuse with 403 unless this terminal is the admin login.

    Named for the key that marks the admin login, ``web.config_panel.enabled``.

    The admin tier is a privilege boundary, not a cosmetic one: hiding a
    control in the page is undone by typing the URL, so every admin-only route
    calls this gate FIRST, ahead of any parameter check and ahead of anything
    that reads or writes state.

    The refusal names the key, so an operator who meets it knows which switch
    produced it rather than suspecting a broken deployment. When the gate is
    closed because the config file could not be read, the refusal names that
    file and the fix instead.

    An app with no flag on its state has made no tier decision -- the lifespan
    always resolves one -- and the gate then refuses rather than opens.

    Args:
        request: Incoming request carrying ``app.state``.

    Raises:
        HTTPException: 403 when this login is not the admin login, or when the
            app never resolved the flag.
    """
    if not getattr(request.app.state, "config_panel_enabled", False):
        unreadable = getattr(request.app.state, "config_unreadable_path", None)
        if unreadable:
            raise HTTPException(status_code=403, detail=unreadable_config_refusal(unreadable))
        raise HTTPException(
            status_code=403,
            detail=(
                "only the admin login may do this; this deployment sets "
                "web.config_panel.enabled: false"
            ),
        )
