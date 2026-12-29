
```python
# DO NOT use these — read and write through osprey.runtime instead
from asyncua import Client
client = Client("opc.tcp://plc.example.org:4840")
node = client.get_node("ns=2;s=Magnet.Q1.Current")
await node.read_value()                  # Bypasses audit logging
await node.write_value(150.0)            # Refused at runtime: RAW_CLIENT_WRITE
await client.write_values([node], [150.0])  # Refused at runtime: RAW_CLIENT_WRITE
await node.call_method("ns=2;s=Magnet.Q1.Reset")  # Not approvable — refused at runtime
```
