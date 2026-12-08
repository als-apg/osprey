"""Panel builder: a CANOPY screen built by chat, proposed for the shared screen library."""

#: The application's name, which is also its panel id and its tool server's name.
APP_NAME = "panel-builder"
#: The backend's routes. The first answers both methods: GET lists the open
#: proposals, POST opens one and is the confirm tool's route.
PROPOSALS_ROUTE = "/api/proposals"
#: What the Screens tab shows on the rows of its Drafts section: the calling
#: terminal's drafts that are in review. ``app.yml`` names the same path.
DRAFTS_ROUTE = "/sections/drafts"
#: The confirm tool, and the argument its bound digest travels in.
PROPOSE_TOOL = "propose_panel"
APPROVED_FIELD = "approved_request"
#: The arguments the person is shown and the digest is taken over.
BOUND_ARGUMENTS = ("draft_id", "area", "title", "note")
#: The backend's status on a deployment that names no forge: sharing is not set
#: up, which is neither a backend that is down (502, 503) nor a request that is
#: wrong (4xx). The tools answer it as a refusal that names the variables to set.
NOT_SET_UP_STATUS = 501
