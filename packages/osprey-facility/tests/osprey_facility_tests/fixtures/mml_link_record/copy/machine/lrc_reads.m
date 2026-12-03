function lrc_reads
% What the library returns reaches the caller: two outputs, and one not asked for.
[value, stamp] = zzl_get({'ZZ:M:ONE'; 'ZZ:M:TWO'}, 0, 'double');
zzl_put('ZZ:M:BACK', [value; stamp]);
zzl_status('ZZ:M:ONE');
zzl_put('ZZ:M:ANS', ans);
end
