function zzl_fail(varargin)
% A function of the synthetic library that refuses its call.
zzl_log('zzl_fail', varargin, nargout);
error('zzl:fail', 'the library refused %s', varargin{1});
end
