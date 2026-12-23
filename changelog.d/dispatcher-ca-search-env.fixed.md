An `epics_ca` trigger finds its channel without a `dispatch.env` entry. When a
triggers file uses the source, the build hands the dispatcher's container
`EPICS_CA_ADDR_LIST`, `EPICS_CA_AUTO_ADDR_LIST` and `EPICS_CA_NAME_SERVERS`
from the deployment's env chain, as a dispatch worker already reads them. A
trigger source of your own names the variables it reads in `host_env`.
