**Breaking change:** a person's own text lives in that person's folder,
`agent/context/<user>/extra.md`. `osprey build` refuses text left in
`agent/context/<user>.md` for a person with a person file; run `osprey upgrade`
to move it (deployment entry 017). When the folder already holds other text, it
stops and lists the two files for you to merge (entry 027). The text no longer
needs a person file: only that person's sessions read it, and the settings page
shows each person only their own text.
