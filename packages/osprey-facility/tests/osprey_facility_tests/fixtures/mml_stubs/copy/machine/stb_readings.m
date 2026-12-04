function stb_readings
% Readings of one step: they replace the armed ones, and the empty list puts those back.
stb_ao();
stb_setpv('SYN01:SP', 4.5);
armed = stb_getpv('SYN:Lifetime');
mml_stub_readings('[{"channel":"SYN:Lifetime","value":9.5},{"channel":"SYN:Step","value":3}]');
step = [stb_getpv('SYN:Lifetime'), stb_getpv('SYN:Step'), stb_getpv('SYN01:SP')];
mml_stub_readings(struct('channel', 'SYN:Step', 'value', 2));
other = [stb_getpv('SYN:Step'), stb_getpv('SYN:Lifetime')];
mml_stub_readings();
again = [stb_getpv('SYN:Lifetime'), stb_getpv('SYN:Step'), stb_getpv('SYN01:AM')];
stb_setpv('SYN:Result', [armed, step, other, again]);
end
