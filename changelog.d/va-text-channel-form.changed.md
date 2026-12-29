**Breaking change:** The virtual accelerator serves a text channel
(`value_type: string`) as a string of at most 39 bytes, or as a character array
of the length the channel states as `shape: [<length>]`; until now each was a
character array of 1,024 elements. A text in the facility files that does not
fit its channel stops `osprey build`, and a put that does not fit is refused.
`osprey upgrade` lists each text you have to settle.

Upgrade entry: facility/023-long-text-channels
