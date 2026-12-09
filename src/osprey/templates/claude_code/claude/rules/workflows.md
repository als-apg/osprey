---
summary: Task planning, agent delegation, and parallel execution
description: How to plan work, delegate to specialized agents, and run independent tasks in parallel
---

# Workflow Rules

## Task List

The operator follows multi-step work on the task list. When you use one, keep
it current:

- Mark a task in progress when you start it, before its first tool call.
- Mark it completed as soon as it is done, before you start the next one.
- Do not leave the updates for the end of the turn.

## Delegate to Specialized Agents

When a task falls within a specialized agent's scope, always delegate to that
agent. Do NOT attempt the work yourself — agents carry domain-specific prompts,
constrained tool sets, and tailored strategies that produce better, safer
results.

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
