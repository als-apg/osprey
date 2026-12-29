
```python
# DO NOT use these — read and write through osprey.runtime instead
import tango
device = tango.DeviceProxy("sys/tg_test/1")
device.read_attribute("Position")     # Bypasses audit logging
device.write_attribute("Current", 150)  # Refused at runtime: RAW_CLIENT_WRITE
from PyTango import DeviceProxy
dev = DeviceProxy("sys/tg_test/1")
dev.write_attribute("Setpoint", 150)  # Refused at runtime: RAW_CLIENT_WRITE
```
