A put with callback to the served Virtual Accelerator is acknowledged as soon
as its own write has been served, in tens of milliseconds at any namespace
size, instead of waiting one or two seconds for a whole periodic pass.
