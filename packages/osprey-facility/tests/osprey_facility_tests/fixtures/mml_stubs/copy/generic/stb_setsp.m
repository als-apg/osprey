function stb_setsp(channels, values)
% A generic setter that sets each channel through the generic setter stb_setpv.
for i = 1:numel(channels)
    stb_setpv(channels{i}, values(i));
end
end
