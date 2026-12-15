function stb_secret
% Writes that hold a credential: by the channel rule and by the mask table.
stb_setpv('SYN:Secret', 'not-in-the-table');
stb_setpv('SYN:Note', ['user:' 'zz-stubs-fake-58']);
stb_setpv('SYN:Token', matlab.net.base64encode(uint8('zz-stubs-fake-58')));
end
