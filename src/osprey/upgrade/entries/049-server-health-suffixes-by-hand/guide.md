# State both endings of a server's health channels

`channel_directory.display.server_health_suffixes` names the endings of the
channels that show a server's `heartbeat` and `uptime`. One you do not state now
has its default ending, `HEARTBEAT` or `UPTIME`. `null` means no such channel.

Each line of the list names a file, what to write there, and the builds that
need it. A repository has one build for `profile.yml` alone and one for
`profile.yml` with each overlay in `profiles/`.

1. Write what the line says. To look up other channels than before, write
   another ending or `null` instead. Either way, state both `heartbeat` and
   `uptime`.
2. Write it in the block that is already there, in the same spelling:

   ```yaml
   # profiles/night.yml
   config:
     channel_directory.display.server_health_suffixes:
       heartbeat: ":HB"
       uptime: null
   ```

3. Do every line of the list before you run `osprey upgrade` again.

- **The line comes back.** Another file states the same setting in another
  spelling, dotted or nested, and wins. Use one spelling in all files.
- **The file is a link or lies in another repository.** Change it where it
  lives, commit it there, and update the link or submodule here.
- **Two blocks share the setting** through a YAML anchor (`&name`, `*name`) or a
  merge (`<<`). Write the two blocks out separately first.
