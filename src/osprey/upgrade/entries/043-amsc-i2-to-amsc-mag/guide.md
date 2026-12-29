# Replace the provider `amsc-i2`

The American Science Cloud i2 service has been switched off, and OSPREY no
longer has the provider `amsc-i2`. The Model Access Gateway (MAG) replaces it,
as the provider `amsc-mag`. It needs an account and a key of its own, serves
other models, and records which user made each call.

Each line of the list names one place by file and line: a value `amsc-i2`, the
block of `amsc-i2` in `providers.yml`, or a model name that `amsc-mag` does not
serve.

## The questions

1. **Does the facility have MAG access and an API key?** How to get them is
   described at <https://docs.amsc.energy.gov/model-access-gateway>. Without
   them, move to another provider in `providers.yml` instead. The steps are the
   same, with that provider's name and models.
2. **May the gateway see who makes each call?** Each call carries the name of
   the user, so that the spend logs of MAG show it. `amsc-i2` never received
   it. The block below says how to turn it off.

Never ask for the key itself, and do not repeat it in an answer, a commit
message or a log. The person writes it into `.env`.

## `providers.yml`

A `providers.yml` beside `profile.yml` replaces the list OSPREY ships, so a
provider the file does not hold cannot be used. Delete the whole block of
`amsc-i2` and put this one in its place:

```yaml
providers:
  amsc-mag:
    api_key: ${AMSC_MAG_API_KEY}
    base_url: https://mag.genesis.americansciencecloud.org/v1
    default_model: claude-sonnet-5-5
    health_model: claude-haiku-5-5
    models:
      - claude-fable-5-2
      - claude-opus-5-5
      - claude-sonnet-5-5
      - claude-haiku-5-5
      - gpt-6-sol
      - gpt-6-luna
      - gpt-6-astra
      - gemini-3.8-flash
```

- Renaming the old block is not enough. Its address, its key and its models are
  all different.
- When nothing uses `amsc-i2`, delete its block and add nothing.
- To keep the user's name out of the calls, add `gateway: none` to the
  `amsc-mag` block, beside `api_key`. The build refuses it under `config:` in
  `profile.yml`.
- When another block takes values from the `amsc-i2` block through a YAML anchor
  (`&name`, `*name`) or a merge (`<<`), write those values out in the other
  block first.
- A line that says the block was left because a file is missing or cannot be
  read: repair that file, or its `extends`, before you delete the block. The
  file may name `amsc-i2` too.

## The places that name `amsc-i2`

Write `amsc-mag` in place of `amsc-i2`. Two places are different:

- **A login file in `tiers/` that states `provider:`.** Delete the line. The
  build refuses it, because every login uses the provider of the deployment.
- **An application or a feature that should call another provider.** Name that
  provider, and a model it serves.

## The model names

| Old name | Name for `amsc-mag` |
| --- | --- |
| `claude-haiku` | `claude-haiku-5-5` |
| `claude-sonnet` | `claude-sonnet-5-5` |
| `claude-opus` | `claude-opus-5-5` |

Any other name in the `models` list of the block works as well. Nothing corrects
an old name: OSPREY sends it as it is, and the gateway answers with an error.

- Change the name in the file and line the list gives. That may be a login file,
  an overlay in `profiles/`, a base that `extends` names, or an agent file in
  `agent/agents/`.
- A top-level `model:` can also be deleted. The deployment then uses the
  `default_model` of its provider, and a login uses the model of the deployment.
- When a line says which build reads the name and another build uses another
  provider, the new name has to suit both. If none does, state `model:` in the
  overlay as well.
- `claude_code.agent_models.<agent>` and the `model:` line of the agent's own
  file have to state the same name.

## `.env`

Delete `AMSC_I2_API_KEY` and set `AMSC_MAG_API_KEY` to the new key, on every host
that runs the deployment. `.env` is not in the repository, so the list does not
name it.

## A file in another place

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives; update the link or the
submodule here afterwards.

Run `osprey upgrade` again when the list is empty.
