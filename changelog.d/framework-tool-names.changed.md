An application or facility tool may now take a name a framework tool carries
(`execute`, `channel_write`, `queue_start` and the like): the approval and
write hooks know the framework's tools by their full name, so such a tool is
gated as its own server's write tool instead of being refused at build.
