
```python
# DO NOT use these — read and write through osprey.runtime instead
import doocs4py
doocs4py.get("FACILITY/DEVICE/LOCATION/PROPERTY")           # Bypasses audit logging
doocs4py.set("FACILITY/DEVICE/LOCATION/SETPOINT", 150.0)    # Refused at runtime: RAW_CLIENT_WRITE
address = doocs4py.Address("FACILITY/DEVICE/LOCATION/PROPERTY")
doocs4py.subscribe(address, callback)                       # Bypasses audit logging
```
