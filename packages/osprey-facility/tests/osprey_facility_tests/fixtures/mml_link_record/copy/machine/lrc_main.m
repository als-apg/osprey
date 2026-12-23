function lrc_main
% The main session's entry: every case that does not end the session.
mml_stub_mark('unit-0001');
lrc_puts();
lrc_reads();
lrc_setpv('ZZ:M:SET', 4.5);
mml_stub_mark('unit-0002');
lrc_fails();
zzl_quiet(1, 'two');
lrc_values();
end
