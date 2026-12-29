"""Machine state: the values of a facility's channel list, saved and compared."""

#: The application's name, which is also its panel id and its tool server's name.
APP_NAME = "machine-state"
#: The backend's routes. ``app.yml`` names the ones the agent may call.
STATUS_ROUTE = "/api/status"
#: GET lists the saved states, POST saves one.
STATES_ROUTE = "/api/states"
STATE_ROUTE = "/api/state"
COMPARE_ROUTE = "/api/compare"
REFERENCE_ROUTE = "/api/reference"
#: The page's alone: no tool deletes.
DELETE_ROUTE = "/api/delete"
