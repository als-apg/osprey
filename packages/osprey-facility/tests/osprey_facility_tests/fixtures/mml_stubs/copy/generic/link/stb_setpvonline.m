function stb_setpvonline(channels, values, mode)
% The link layer: puts the values, waiting or not.
if strcmp(mode, 'nowait')
    lcaPutNoWait(channels, values, 'double');
else
    lcaPut(channels, values, 'double');
end
end
