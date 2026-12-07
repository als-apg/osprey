function stb_setpv(channel, value, mode)
% A generic setter: hands the channel and value to the link layer.
if nargin < 3
    mode = 'wait';
end
stb_setpvonline(channel, value, mode);
end
