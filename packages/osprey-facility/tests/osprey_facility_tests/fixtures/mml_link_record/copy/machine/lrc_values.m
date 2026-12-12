function lrc_values
% Gets whose returned values are recorded: a number, a waveform and a text per channel.
[value, stamp] = zzl_read({'ZZ:M:ONE'; 'ZZ:M:KEY:Secret'}, 0, 'double');
wave = zzl_read({'ZZ:M:ONE'; 'ZZ:M:TWO'}, 3, 'wave');
text = zzl_read({'ZZ:M:ONE'; 'ZZ:M:TWO'}, 0, 'char');
one = zzl_read('ZZ:M:ONE', 3, 'wave');
try
    zzl_read({'ZZ:M:ONE'; 'ZZ:M:REFUSED'}, 0, 'double');
catch
end
zzl_put('ZZ:M:READ', {value(2); stamp; wave(2, :); text{2}; one});
end
