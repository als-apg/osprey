Any web-terminal login can propose a setting change from the settings page:
a row it may change offers a control, each change becomes one line in
**proposed changes** marked `LOOSENS` or `TIGHTENS`, and **Review and send**
sends them to the admin as a change request, with an optional reason. **Your
change requests** shows where each line stands and appears once a request has
been sent. The admin login lists **Incoming change requests**, accepts or
declines each line, and prepares one pull request against the deployment's
files from the accepted ones; a change takes effect once that pull request is
merged and the deployment rebuilt. The new `change_proposals:` profile block
deploys the `change-proposals` service that opens the pull request with its
own forge token. Under **Checks**, a watchdog can be proposed on or off,
including one the deployment ships switched off. The assistant's
`draft_setting_change` tool adds a line to the login's proposed changes; it
writes no setting and never sends.
