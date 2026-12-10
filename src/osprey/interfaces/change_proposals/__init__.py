"""The change-proposals service: accepted setting changes as one pull request.

A built-in service in its own container, the one place a deployment's forge
token lives for settings changes. It is declared only in admin renders, so the
gate admits only an admin's terminal, and it is told request and line ids
only: every line and decision is re-read from the request store, which is
bound into the container read-only. It never writes the store; the admin
terminal records every state change from its answers.

``POST /preview`` answers, for lines that are sent or accepted (or the calling
admin's own draft lines), the file each lands in, whether that file is added
or replaced, the base value on the forge, whether the base moved since it was
seen, and the marks recomputed against it. ``POST /proposals`` takes lines the
admin terminal moved to ``preparing``, checks the base again, judges every
line, writes the files, runs the bounded build checks, commits on the branch
the decisions record and opens one pull request.

:data:`PREPARE_BUDGET_S` bounds one ``/proposals`` call; the terminal's call
timeout, the stale-``preparing`` threshold and the panel entry's read timeout
are derived from it.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "BASE_BRANCH_ENV",
    "FORGE_PREFIX",
    "NOT_SET_UP_STATUS",
    "PREPARE_BUDGET_S",
    "PREVIEW_ROUTE",
    "PROFILE_DIR_ENV",
    "PROPOSALS_ROUTE",
    "SERVICE_NAME",
]

#: The service's name, as the deployment declares its panel entry.
SERVICE_NAME: Final = "change-proposals"

#: The longest one ``/proposals`` call may take, in seconds. Checked before
#: the commit and before the request is opened; once spent, the branch is
#: deleted and nothing is opened.
PREPARE_BUDGET_S: Final[float] = 90.0

#: The prefix of the variables that name the forge: ``CHANGE_PROPOSALS_FORGE``,
#: ``CHANGE_PROPOSALS_FORGE_URL``, ``CHANGE_PROPOSALS_PROJECT`` and
#: ``CHANGE_PROPOSALS_TOKEN``.
FORGE_PREFIX: Final = "CHANGE_PROPOSALS"

#: The branch pull requests are opened against; ``main`` when unset.
BASE_BRANCH_ENV: Final = "CHANGE_PROPOSALS_BASE_BRANCH"

#: The deployment's profile directory inside the repository; ``.`` when unset.
PROFILE_DIR_ENV: Final = "CHANGE_PROPOSALS_PROFILE_DIR"

#: The status of an answer from a service whose forge is not set up.
NOT_SET_UP_STATUS: Final = 503

#: The read-only route answering what a set of lines would change.
PREVIEW_ROUTE: Final = "/preview"

#: The route that opens the pull request.
PROPOSALS_ROUTE: Final = "/proposals"
