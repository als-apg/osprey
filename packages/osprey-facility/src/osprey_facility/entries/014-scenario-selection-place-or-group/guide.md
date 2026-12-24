# Select channels by place or group

A scenario selects channels under `still` and `channel_faults`. A selection now
names the place or the group that holds the channels, never a model:

| Before | Now |
| --- | --- |
| `{model: SR, engine_role: monitor}` | `{place: SR, engine_role: monitor}` |

A model is not a place, even where the two share a name. `place` takes in every
channel at the place and under it, so it can select more channels than the
model owned, or fewer when the model reaches past the place. Which one holds
the channels you mean is yours to say.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **The selection names only a model**: write `place: <place>` or
   `group: <group>` in place of `model: <model>`. When the model covers several
   places, write one selection for each.
2. **The selection names a place or a group as well**: delete `model`. The
   selection then takes in the channels there that other models own; narrow it
   with `signal`, `engine_role` or `plane` when you do not mean them.
3. When no selection fits, list the channels by address.
4. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
5. Run `osprey upgrade` again.
