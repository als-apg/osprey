function [value, stamp] = zzl_read(varargin)
% A get of the synthetic library: one row per channel, in the type asked for.
zzl_log('zzl_read', varargin, nargout);
names = cellstr(varargin{1});
n = numel(names);
if any(strcmp(names, 'ZZ:M:REFUSED'))
    error('zzl:read', 'the library read no %s', 'ZZ:M:REFUSED');
end
switch varargin{3}
    case 'char'
        value = arrayfun(@(k) sprintf('text %d', k), (1:n).', 'UniformOutput', false);
    case 'wave'
        value = (1:n).' * (1:varargin{2});
    otherwise
        value = 10.5 * (1:n).';
end
stamp = 7;
end
