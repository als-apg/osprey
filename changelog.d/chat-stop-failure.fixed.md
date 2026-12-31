**Stop** in the chat no longer fails in silence. When the agent does not take
the stop, or does not answer within 10 seconds, the chat says so, keeps showing
the running turn and takes another press at once. A stop that arrives late
never reaches the next turn. `POST /api/chat/{chat_id}/interrupt` answers 502
`interrupt_failed` when the interrupt failed, instead of 204.
