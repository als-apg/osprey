An `opcua` control-system connector reads and writes the Variable nodes of one
OPC UA server through `asyncua`, with `osprey set connector=opcua` to select
it; scripts and notebooks cannot write through `asyncua` around it, and OPC UA
method calls are refused wherever limits checking is on.
