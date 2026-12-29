## The Write Switch

The login's write switch has three positions per control target: **off** refuses
every write, **asked** puts each write before a person first, and **allowed**
runs it without a prompt, limits still applied. The tier caps the switch:
`never`, `asked` or `allowed`. A writing script runs with
`execution_mode: "readwrite"`; readonly runs refuse writes. Report a refused
write; never retry it by another route.
