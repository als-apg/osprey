The control-target popover sends every stop pressed while another request is
still out. Before, it kept only the last one, so **Turn all writes off**
followed by *off* on one machine never reached the server. A stop that is
refused or gets no answer no longer hides its message when the next one is
sent.
