`decline_request()` refuses a program's write request as its owner: the grant
the holder waits for is written already revoked, so `approved_grant()` answers
`auth_revoked` with `Declined by <login>.` at once rather than at the request's
expiry, and the request can no longer be approved. A declined grant authorizes
no write, and a listing keeps it until the request's expiry. A decline only
reads the owner's control-context record: it creates none and changes none.
`read_grant()` reads one grant by id, so a surface can tell a declined request
from an approved one. A revoked grant now tells its holder who stopped it.
