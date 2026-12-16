The virtual accelerator serves Channel Access alone when its process is
started with `VA_TRANSPORTS=ca`: no PVAccess server is created, the process
opens no PVAccess socket, and the model RPC is not served. Unset, or
`ca,pva`, serves both transports as before. It needs `lume-pva-apg` 0.1.7.
