Two scenarios of one active set conflict only when they write the same
quantity: the same error field on the same target of one model, or the same
address. Scenarios that state different fields on one target compose again,
such as a `polarity` and an `offset` on one reading, and the composite applies
both fields. An override and an error on one channel compose as well. A
conflict between two errors names `<target>/<field>`. A channel fault, a
`noise` and a `couple` still conflict with an error on their channel.
