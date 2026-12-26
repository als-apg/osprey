`osprey.apps.sdk.testing.write_tree` now stamps the `facility/` root it creates
with the `.osprey-format` file `osprey init` writes, once the tree holds
machine facts, so the trees `synthetic_deployment` builds carry the stamp too.
A root that already existed is never stamped.
