# Finish the move of each person's own text

A person's own text is read from `agent/context/<user>/extra.md` only. An
earlier entry moved every text it could out of the older place,
`agent/context/<user>.md`. This entry is done when no person with a person file,
`users/<user>.yml`, has text in the older place.

## What to do

Each line of the list names one person:

- **Both files exist.** Compare the two. Put the text the person should have in
  `agent/context/<user>/extra.md` and delete `agent/context/<user>.md`. When
  `extra.md` is a link, replace it with a plain file holding the text first: the
  link may lead to the file you are about to delete.
- **The text is still in the retired place.** A plain file or a link stands
  where a directory belongs, or a directory on the way is a separate git
  repository. Make `agent/context/<user>/` a plain directory, then move the text
  to `extra.md` in it. An `agent/context/<user>.md` that is a link to nothing
  can be deleted.

Text meant for every login belongs in `agent/context/base.md`.

Run `osprey upgrade` again when the list is empty.
