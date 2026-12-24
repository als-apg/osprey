**Breaking change:** The facility slot `seeds` (`simulation/seeds.yaml`) is now
`behaviours` (`simulation/behaviours.yaml`) and a behaviour's `nominal` is
`start`; the old path and key are refused. The facility entries
`005-behaviours-file` and `007-behaviours-keys` rename them, and
`006-behaviours-file-by-hand` and `010-behaviours-keys-by-hand` name what is
left for a person.
