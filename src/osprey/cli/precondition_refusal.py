"""How the CLI shows an unmet deployment precondition.

One renderer, shared by the deploy verbs and ``osprey build``, because every
:class:`~osprey.deployment.errors.DeploymentPreconditionError` carries the same
three fields and an operator who has read one refusal should recognise the
next. It reads the fields and never ``str(exc)``, which holds the same reason
and fix line as one text, so nothing prints twice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from osprey.cli import output

if TYPE_CHECKING:
    from osprey.deployment.errors import DeploymentPreconditionError

__all__ = ["render_precondition_refusal"]


def render_precondition_refusal(
    exc: DeploymentPreconditionError,
    *,
    nothing_done: str | None = None,
    mark: bool = True,
) -> None:
    """Print an unmet precondition: what is not true, then the one fix.

    Every :class:`~osprey.deployment.errors.DeploymentPreconditionError` carries
    the same three fields, so ONE renderer serves all of them: no verb
    hand-writes a per-error string, and a new precondition needs no new handler.
    The fields land on :func:`osprey.cli.output.fail`'s three in order, which is
    why the error type was given them. This only prints; the caller ends the run.

    :param exc: The refusal, carrying ``summary``/``reason``/``remedy``.
    :param nothing_done: What is unchanged as a result ("Nothing was started."),
        for the verbs that act and know it. ``None`` where the verb changed
        nothing whether it refused or not, or cannot say what it left untouched.
    :param mark: ``False`` where the refusal left through an open phase, whose
        ``✗`` is already the run's one failure marker. Decided by the CALLER:
        this same renderer serves verbs that refuse outside any phase and so
        have no marker to continue.
    """
    cause = exc.reason if nothing_done is None else f"{exc.reason}\n{nothing_done}"
    output.fail(exc.summary, cause, exc.remedy, mark=mark)
