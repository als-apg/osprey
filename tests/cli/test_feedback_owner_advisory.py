"""``osprey build`` naming a half-redirected feedback destination.

Feedback has ONE destination — whoever owns the deployment — reached by two
independent settings. Moving one and leaving the other pointed upstream sends
half a facility's reports to the OSPREY maintainers, who cannot answer them.
The symptom is invisible from the deployment itself, so the build says it.

Advisory only: a deployment that genuinely wants mail locally and issues
upstream is buildable, it is just asked to mean it.
"""

from __future__ import annotations

import pytest

from osprey.cli.build_profile_reach import feedback_owner_advisories
from osprey.interfaces.web_terminal.feedback_destination import (
    DEFAULT_FEEDBACK_EMAIL,
    DEFAULT_FEEDBACK_GITHUB_REPO,
)

FACILITY_EMAIL = "controls@example.org"
FACILITY_REPO = "facility/ops"


def _config(**feedback: object) -> dict:
    """A rendered config carrying only the `web.feedback` block under test."""
    return {"web": {"feedback": feedback}}


class TestHalfMovedDestination:
    def test_a_moved_email_with_an_upstream_repo_is_named(self):
        advisories = feedback_owner_advisories(
            _config(email=FACILITY_EMAIL, github_repo=DEFAULT_FEEDBACK_GITHUB_REPO)
        )
        assert len(advisories) == 1
        assert "web.feedback.email" in advisories[0]
        assert "web.feedback.github_repo" in advisories[0]
        assert "web.feedback.owner" in advisories[0]

    def test_a_moved_email_with_an_unspelled_repo_is_named(self):
        """Absent is not silence: the tracker default still aims upstream."""
        advisories = feedback_owner_advisories(_config(email=FACILITY_EMAIL))
        assert len(advisories) == 1
        assert DEFAULT_FEEDBACK_GITHUB_REPO in advisories[0]


@pytest.mark.parametrize(
    "config",
    [
        # The shipped mail default is blank, so it is a retired channel. There is no
        # "upstream email" half to leak: a deployment that names its own tracker and
        # says nothing about mail offers no mail channel, which is a coherent posture
        # rather than a half-finished edit.
        pytest.param(
            _config(email=DEFAULT_FEEDBACK_EMAIL, github_repo=FACILITY_REPO),
            id="moved-repo-shipped-email",
        ),
        # Absent reads as the shipped default, and the shipped default is blank.
        pytest.param(_config(github_repo=FACILITY_REPO), id="moved-repo-unspelled-email"),
        pytest.param(_config(email=FACILITY_EMAIL, github_repo=FACILITY_REPO), id="both-moved"),
        # The shipped deployment is owned by the OSPREY project, coherently.
        pytest.param(
            _config(email=DEFAULT_FEEDBACK_EMAIL, github_repo=DEFAULT_FEEDBACK_GITHUB_REPO),
            id="neither-moved",
        ),
        pytest.param({}, id="no-web-block"),
        pytest.param({"web": {}}, id="no-feedback-block"),
        # Blank is a deliberate posture, not a half-finished edit.
        pytest.param(
            _config(email="", github_repo=DEFAULT_FEEDBACK_GITHUB_REPO),
            id="empty-email-upstream-repo",
        ),
        pytest.param(
            _config(email="   ", github_repo=DEFAULT_FEEDBACK_GITHUB_REPO),
            id="blank-email-upstream-repo",
        ),
        # A retired channel delivers nothing, so it cannot be the leaking half.
        pytest.param(_config(email=FACILITY_EMAIL, github_repo=""), id="retired-repo-moved-email"),
        # Neither channel reaches anyone; that is the air-gapped posture.
        pytest.param(
            _config(email=DEFAULT_FEEDBACK_EMAIL, github_repo=""), id="retired-repo-shipped-email"
        ),
        # An air-gapped deployment offers no outbound channel at all.
        pytest.param(_config(email="", github_repo=""), id="both-retired"),
        # Naming an owner is the coherent way to redirect; it is never a half-move.
        # The email alone would be one, so only the owner block keeps these silent.
        pytest.param(
            _config(owner={"email": FACILITY_EMAIL}, email=FACILITY_EMAIL), id="owner-email"
        ),
        pytest.param(
            _config(
                owner={"tracker": {"kind": "gitlab", "target": "https://git.example.org/x"}},
                email=FACILITY_EMAIL,
            ),
            id="owner-tracker",
        ),
    ],
)
def test_a_coherent_destination_is_silent(config):
    assert feedback_owner_advisories(config) == []


class TestOwnerBlock:
    @pytest.mark.parametrize(
        "owner",
        [
            # A `name:` with no destination redirects nothing.
            pytest.param({"name": "Example Controls"}, id="names-only-itself"),
            pytest.param("nonsense", id="unusable-text"),
            pytest.param(3, id="unusable-number"),
            pytest.param([], id="unusable-list"),
        ],
    )
    def test_an_owner_with_no_destination_does_not_silence_a_half_move(self, owner):
        advisories = feedback_owner_advisories(_config(owner=owner, email=FACILITY_EMAIL))
        assert len(advisories) == 1
