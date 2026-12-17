The Simple-view chat can take voice input. A mic icon beside Send records the
operator, a Whisper model on the server turns the speech into text, and the
text lands in the message box for the operator to review and send; nothing is
sent on its own and no audio is kept. `web.voice.inputs` lists the ways to
talk: `button` (hold the icon, the default), `key` (hold `web.voice.key`,
default Ctrl+Shift+Space) and `mic` (click the icon to listen for a
push-to-talk microphone); `[]` turns voice off. Voice needs the new `voice`
extra, `ffmpeg`, and the model file on the server (`web.voice.model`,
`web.voice.model_dir`); without them the icon stays hidden. The model loads in
a worker process on the first clip and stops after `web.voice.idle_minutes`
without one; `web.voice.threads` caps its CPU threads.
