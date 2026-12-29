**Breaking change:** a person's own text lives in that person's folder,
`agent/context/<user>/extra.md`. `osprey build` refuses text left in
`agent/context/<user>.md` for a person with a person file; run `osprey upgrade`
to move it (deployment entry `017-person-text-to-folder`). When the folder
already holds other text, it stops and lists the two files for you to merge
(`027-person-text-to-folder-by-hand`). The text no longer needs a person file:
only that person's sessions read it, and the settings page shows each person
only their own text.

Upgrade entry: deployment/017-person-text-to-folder, deployment/027-person-text-to-folder-by-hand
