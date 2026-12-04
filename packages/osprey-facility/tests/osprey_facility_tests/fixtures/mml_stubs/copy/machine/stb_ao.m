function stb_ao
% A synthetic AO: one family, the set point and monitor of two devices.
AO.SYN.FamilyName = 'SYN';
AO.SYN.Setpoint.ChannelNames = ['SYN01:SP'; 'SYN02:SP'];
AO.SYN.Setpoint.DeviceList = [1 1; 1 2];
AO.SYN.Monitor.ChannelNames = ['SYN02:AM'; 'SYN01:AM'];
AO.SYN.Monitor.DeviceList = [1 2; 1 1];
setappdata(0, 'AcceleratorObjects', AO);
end
