When a preset gains a bundled application, `osprey init --revalidate` now copies
the application into `apps/<name>/` along with adding its entry to
`profile.yml`. Before, it added only the entry, and `osprey validate` then
failed. A directory of that name you already have is kept.
