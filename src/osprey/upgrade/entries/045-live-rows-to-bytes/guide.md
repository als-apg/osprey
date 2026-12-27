# Limit a run's live data in bytes

The Bluesky bridge keeps the data of recent runs in memory, for the web panel.
`live_max_rows_per_run` limited it to a number of rows. The limit is now
`bluesky.live_max_bytes_per_run`, in bytes, because one row can hold one number
or a whole camera image. The build refuses the old key.

Each line of the list names one place by file and line.

## The question

**Does a run need more, or less, than 20,000,000 bytes in memory?** That is the
default. It holds 625,000 numbers: for example 10,000 rows of 62 numbers each.
Rows past the limit are not kept in the live data, but they are still counted, so
a run shows its true length.

Deleting the old line is right for most deployments.

## Delete the line

When the line was the only one in its block, do not leave an empty heading. An
empty heading means `null`, and takes away what the files below it say.

| Block that is left empty | Write |
| --- | --- |
| `bluesky:` in `profile.yml`, an overlay or a base | `bluesky: {}` |
| `services.bluesky:`, or another heading, under `config:` | Nothing: delete the heading too. |
| `config:` | Nothing: delete the heading too. |
| `bluesky:` in a login file | Nothing: delete the heading too. |

## Set another limit

Count the values of one row. Each element of an array counts as one value.
Multiply:

> rows × values in a row × 32

Text takes one byte more for each character. For 50,000 rows of 20 numbers:

```yaml
bluesky:
  live_max_bytes_per_run: 32000000
```

- The host needs that much memory for each run it keeps. `bluesky.live_max_runs`
  says how many, 50 by default.
- Write the limit in the file that had the old line. The new key belongs in the
  `bluesky:` block, also when the old one stood under `config:`. It holds for
  both lanes of `bluesky.second_lane`.

## A login file

A login cannot limit a run, because all logins share one bridge. Delete the
whole `bluesky:` block there. When a limit is needed, it goes into `profile.yml`.

## A file that has to be repaired first, or lies elsewhere

- When the line says that the file cannot be read, repair it, and look at the
  list again.
- A file in another repository, or behind a link, is changed where it lives.
  Update the link or the submodule here afterwards.

Run `osprey upgrade` again when the list is empty.
