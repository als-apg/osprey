The two write paths handle a write the machine did not confirm differently:
`osprey.runtime.write_channel` raises, while `channel_write` reports it in the
result's `outcome`.
