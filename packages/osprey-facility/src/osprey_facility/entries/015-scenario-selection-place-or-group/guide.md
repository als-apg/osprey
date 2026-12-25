# Finish the channel selections that name a model

A scenario selects channels under `still` and `channel_faults`. A selection
names the place or the group that holds the channels, never a model:

| Before | Now |
| --- | --- |
| `{model: SR, engine_role: monitor}` | `{place: SR, engine_role: monitor}` |

The step `scenario-servers-and-selections` listed by address what each selection
under `still` selected, where the facility's own files say. The selections it
left are listed below, each with its file and line. It leaves:

- a selection that states `engine_role` or `plane`, which the model's engine
  knows and the files do not;
- a selection that also names a `place`, when a device of the model states no
  place, or one its lattice deck can narrow;
- a selection that selects no float reading, or names a model, place or group
  the facility does not have;
- a selection by model under `channel_faults`;
- a list that uses a YAML anchor or alias, or a scenario written on one line in
  braces;
- a scenario that is a link or lies in another git repository;
- every selection, while a file the step reads does not load.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **The selection names only a model, with or without `signal`, `engine_role`
   or `plane`**: write `place: <place>` or `group: <group>` in place of
   `model: <model>`. A model is not a place, even where the two share a name:
   `place` takes in every channel at the place and under it, so it can select
   more channels than the model wires, or fewer when the model reaches past the
   place. When the model covers several places, write one selection for each.
2. **The selection names a place or a group as well**: delete `model`. The
   selection then takes in the channels there that other models wire. Narrow it
   with `signal`, `engine_role` or `plane` when you do not mean them.
3. **The selection selects nothing**: delete it, or correct the name.
4. When no selection fits, list the channels by address.
5. When the file is a link or lies in another git repository, change it there
   and commit in that repository.
6. Run `osprey upgrade` again, then `osprey build`. The build stops on a
   selection that matches no channel.
