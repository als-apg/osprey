function lrc_puts
% A put that waits and one that does not, from one line with one set of arguments.
names = {'zzl_put', 'zzl_putnw'};
for k = 1:2
    feval(names{k}, {'ZZ:M:ONE'; 'ZZ:M:TWO'}, [1.5; -2], 'double');
end
zzl_put('ZZ:M:NOTE', {'unit seven'});
zzl_put('ZZ:M:WORD', int32([1 2; 3 4]), 'native');
end
