function stb_catch
% A read with no value: the stand-in's error is caught here.
try
    stb_getpv('SYN:Unknown');
catch
end
end
