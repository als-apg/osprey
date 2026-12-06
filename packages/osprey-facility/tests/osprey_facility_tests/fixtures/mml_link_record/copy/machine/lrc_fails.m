function lrc_fails
% The library's error reaches the caller's catch as it was raised.
try
    zzl_fail('ZZ:M:ONE', 9);
catch err
    zzl_put('ZZ:M:CAUGHT', {err.identifier; err.message; err.stack(1).name});
end
end
