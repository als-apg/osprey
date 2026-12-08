function stb_defaults
% Default readings: the read-back, partner and reading rules stay ahead of the default.
stb_ao();
stb_setpv('SYN01:SP', 4.5);
back = stb_getpv('SYN01:SP');
partner = stb_getpv('SYN01:AM');
lifetime = stb_getpv('SYN:Lifetime');
unknown = ones(1, 3);
for k = 1:3
    unknown(k) = stb_getpv('SYN:Unknown');
end
two = lcaGet({'SYN:D1'; 'SYN:D2'}, 4);
text = lcaGet({'SYN:T'}, 0, 'char');
stb_setpv('SYN:Result', [back, partner, lifetime, unknown, size(two), nnz(two)]);
stb_setpv('SYN:Text', text{1});
end
