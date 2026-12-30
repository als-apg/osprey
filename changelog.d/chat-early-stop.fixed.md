**Stop** in the chat now also stops a prompt whose turn has not started. Pressed
while the agent was still starting, or just after the prompt was sent, the stop
was lost: the chat looked idle and the agent worked on. Now the agent never gets
the prompt, or its turn is interrupted as soon as it begins, and the chat shows
the turn as running until then. A prompt sent after the stop is not affected.
