function stb_reads
% Reads: a set point's read-back, two monitor partners and a condition reading.
sp = stb_getpv('SYN01:SP');
am1 = stb_getpv('SYN01:AM');
am2 = stb_getpv('SYN02:AM');
lifetime = stb_getpv('SYN:Lifetime');
stb_setpv('SYN:Echo', [sp, am1, am2, lifetime]);
end
