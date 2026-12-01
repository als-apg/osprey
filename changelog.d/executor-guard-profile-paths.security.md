The python executor now refuses writes by agent code, in either mode, to the
paths your profile names under the keys OSPREY protects, such as a Bluesky plan
directory, a CA bundle, a registry module or a search corpus. The build writes
the exact list for a deployment as `protected_paths` in `build/config.yml`; the
python executor architecture page says where it comes from and what is not
covered. Removing, renaming or moving a directory that contains a protected
location is refused as well.
