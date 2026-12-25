The control-target chip uses an answer that takes longer than its poll, so a
slow server no longer leaves an old target on screen or a landed switch at
`switching…`. When a read fails or has no answer after 8 seconds, the chip and
its popover stay, marked *not confirmed since* the last good read: **off**,
**Turn all writes off** and **Revoke** are still sent, while turning writes on
and **Switch to** wait for the next good read. A watchdog flag read that hangs
ends the same way, and the next poll reads again.
