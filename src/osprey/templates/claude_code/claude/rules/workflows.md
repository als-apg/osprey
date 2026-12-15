---
summary: Task list and parallel execution
description: How to keep the task list current and run independent tasks in parallel
---

# Workflow Rules

## Task List

The operator follows multi-step work on the task list. When you use one, keep
it current:

- Mark a task in progress when you start it, before its first tool call.
- Mark it completed as soon as it is done, before you start the next one.
- Do not leave the updates for the end of the turn.

## Run Independent Tasks in Parallel

When your task list contains steps that do not depend on each other's results,
launch them as parallel sub-agent calls. This dramatically reduces wait time
for the operator.

**Parallel when independent:** If task B does not need the output of task A,
run them together. Examples: searching multiple sources for the same topic,
finding channels for different subsystems, creating multiple plots from
already-collected data.

**Sequential when dependent:** If task B needs the output of task A, run them
in order. Examples: find channels then read their values, collect data then
plot it, read a value then decide whether to write.
