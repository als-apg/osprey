The virtual accelerator can record every Channel Access put it receives.
`VA_PUT_RECORD` names a file that gets one line when a put arrives, with the
value received, and one with its verdict and the value applied, in arrival
order; a refused put is recorded as a refusal with its cause and no applied
value. PVAccess puts are not recorded, which the record's header states.
Unset, the default, nothing is recorded.
