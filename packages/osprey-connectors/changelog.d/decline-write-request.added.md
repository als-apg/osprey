An owner can decline a program's write request with `decline_request()`, so
the program stops waiting at once instead of at the request's expiry. The grant
the holder waits for is written already revoked: `approved_grant()` raises
`auth_revoked` with the detail `Declined by <login>.`, a write named under it
is refused the same way, and the request can no longer be approved. A listing
keeps the declined grant until the request's expiry, so the request is not
shown as waiting again. A decline only reads the owner's control-context
record: it creates none and changes none. `approved_grant()` and
`start_lease()` now say who stopped a revoked grant (`Stopped by <login>.`).
