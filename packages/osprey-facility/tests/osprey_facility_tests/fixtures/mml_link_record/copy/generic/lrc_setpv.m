function lrc_setpv(channel, value)
% A generic setter: hands the channel and value to the link.
zzl_put(channel, value, 'double');
end
