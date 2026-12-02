The in-process simulator sends the writes of a batch together instead of one
after the other, so a batch takes about as long as one write, and a write the
simulator refuses at the send is still refused alone.
