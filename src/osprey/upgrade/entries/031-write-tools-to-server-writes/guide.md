# Name each write tool on its server

`control_system.write_tools` listed extra tools that write to the machine. That
list is gone. Each facility server now names its own write tools, by bare name:

```yaml
mcp_servers:
  site:
    writes: [push]
```

## The question

**For each listed tool, which server provides it, and is it the only tool of
that server that writes?**

A tool named `mcp__site__push` is the tool `push` of the server `site`. For any
other spelling, look for the tool in the code of the servers under
`mcp_servers:`.

## What to do

1. Find the server's entry under `mcp_servers:` in the profile. If it already
   has a `writes:` list, add the tool to it.
2. If it has none, write one that names **every** tool of the server that
   writes, not only the one listed here. Read the server's code to find them,
   and ask the facility when you cannot tell.
3. If the server attaches the `writes_check` hook to all its tools
   (`hooks: {pre_tool_use: [writes_check]}`), delete that hook: `writes:`
   takes its place, and the build refuses the hook on a facility server.
4. Delete `control_system.write_tools`.

| The listed tool | What to do |
| --- | --- |
| `mcp__site__.*`, a whole server | Name each write tool of that server in its `writes:` list. |
| A tool of an application in `apps/` | List it under `tools.approval` in the application's `app.yml`, not under `read`. |
| A tool of a server that is no longer in the profile | Drop it. |
| A tool of one of OSPREY's own servers | OSPREY decides which of those write. If the tool is not one of them, ask the facility before you drop it: it is no longer checked as a write. |

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives.

Run `osprey upgrade` again when the list is empty.
