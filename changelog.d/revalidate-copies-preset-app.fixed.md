`osprey init --revalidate` now copies a bundled application into `apps/<name>/`
when it adds the application a preset newly lists to `profile.yml`, so
`osprey validate` no longer stops at an entry that names no application. A
directory of that name you already have is kept and named under "left for you".
