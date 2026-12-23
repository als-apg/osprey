**Breaking change:** the scaffold gallery no longer creates, edits or deletes
artifacts, and `osprey build` and `osprey validate` refuse a profile, tier or
person file that still sets `web.scaffold_gallery.write_enabled`: delete the
key. Own an artifact with `osprey scaffold claim` and edit it in the profile.
