The web terminal's control-target row shows how many programs' write requests
wait for your approval: a count on the machine icon and a line, *2 write
requests waiting · Review*, that opens a review dialog. The dialog lists the
requests, shows the selected one in full, and approves or declines it; a
declined request ends the program's wait at once. After the answer to the last
waiting request the dialog closes. While others wait, or when the selected
request leaves the list, no request is selected until you choose one.
`GET /api/terminal/posture` reports the count as `write_requests_waiting`,
and a panel can open the dialog by posting
`{type: 'osprey:review-write-request', request_id}` to the terminal. The row no
longer shows the service-health dot; the collapsed sidebar shows the write
state as a dot on the machine icon. The card, the approve and revoke routes,
Revoke in the control-target popover and `osprey write-authorization approve`,
`list` and `revoke` name a declined request as declined, with who declined it.
In the control-target popover, a waiting request and an authorization in force
each read as one sentence that names the machine as its row does (*Optimizer
asks for 18 writes on Simulator*), with the program's label beneath it; ids in
a label are left out there and in the dialog's list.
