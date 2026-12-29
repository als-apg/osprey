The Simple-view chat can take voice input: a mic icon beside Send records the
operator, a Whisper model on the server turns the speech into text, and the
text lands in the message box for the operator to read and send. It needs the
new `voice` extra, `ffmpeg` and the model file on the server, and `web.voice`
sets the ways to talk (hold the icon, hold a key, or listen for a push-to-talk
microphone); without the three there is no icon.
