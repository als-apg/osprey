function value = stb_getpv(channel)
% A generic getter: reads one channel through the link.
value = lcaGet(channel, 0, 'double');
end
