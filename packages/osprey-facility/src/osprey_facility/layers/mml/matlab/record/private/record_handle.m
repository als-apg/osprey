function record_handle_value__ = record_handle(record_handle_text__, record_handle_captured__)
%RECORD_HANDLE The function handle whose func2str text is TEXT.
%   A name ("@sin") becomes str2func of the name. An anonymous function
%   ("@(x)x+k") is made again from its text; with CAPTURED, a 1x1 struct of
%   the values it captured, those values are put in this workspace first, so
%   the new function captures the same values. The local names carry a
%   suffix no recorded variable is expected to have.
if record_handle_text__(1) ~= '@'
    error('mml_record:format', 'a function handle text %s does not start with @', ...
        record_handle_text__);
end
if numel(record_handle_text__) < 2 || record_handle_text__(2) ~= '('
    record_handle_value__ = str2func(record_handle_text__(2:end));
    return
end
if nargin < 2
    record_handle_value__ = str2func(record_handle_text__);
    return
end
for record_handle_name__ = fieldnames(record_handle_captured__).'
    eval(sprintf('%s = record_handle_captured__.(record_handle_name__{1});', ...
        record_handle_name__{1}));
end
record_handle_value__ = eval(record_handle_text__);
end
