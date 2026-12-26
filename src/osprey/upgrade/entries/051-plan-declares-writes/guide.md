# Say which of your plans move something

A Bluesky plan that says `"writes": False` in its `PLAN_METADATA` is now refused
before its first write. Before, it ran. Each line of the list names a plan file
that says `False` and takes a channel to move.

**Does the plan set that channel?**

- **Yes.** Say so in `PLAN_METADATA`:

  ```python
  "writes": True,
  ```

- **No, it only reads it.** Keep `False`, and give the parameter the readable
  type, in the `import` line too:

  | Instead of | Write |
  | --- | --- |
  | `MovableChannels` | `ReadableChannels` |
  | `MovableChannel` | `ReadableChannel` |
  | `OptionalMovableChannel` | `OptionalReadableChannel` |

A plan nobody uses any more can be deleted. A file that is not valid Python has
to be repaired first. A file in another repository, or behind a link, is changed
where it lives.

Run `osprey upgrade` again when the list is empty.
