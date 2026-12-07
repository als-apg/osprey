function [value, stamp] = zzl_get(varargin)
% A function of the synthetic library with two outputs.
zzl_log('zzl_get', varargin, nargout);
value = 42.5 * ones(numel(cellstr(varargin{1})), 1);
stamp = 7;
end
