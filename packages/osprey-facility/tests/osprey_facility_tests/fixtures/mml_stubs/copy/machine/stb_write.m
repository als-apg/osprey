function stb_write
% Writes from hand-written code through the generic layer to the link.
stb_setsp({'SYN01:SP'; 'SYN02:SP'}, [1.5; 2.5]);
stb_setpv('SYN:Mode', 'fast', 'nowait');
stb_setpvonline({'SYN:A'; 'SYN:B'}, [10; 20], 'wait');
end
