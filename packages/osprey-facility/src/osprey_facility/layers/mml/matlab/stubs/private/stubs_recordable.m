function y = stubs_recordable(x)
%STUBS_RECORDABLE X with every value the typed record cannot hold replaced.
%
%   A value of a class outside the record's list (MML_RECORD_DUMPS stops
%   with mml_record:class on it), such as a graphics handle among a
%   function's inputs, becomes struct('unrecordable', <its class>). Struct
%   fields and cell elements are replaced in place, so the rest of the
%   value is kept. The caller holds the observer's caught-error stop
%   (STUBS_QUIET): the test of each value raises and catches.

y = x;
try
    mml_record_dumps(x);
    return
catch err
    if ~strcmp(err.identifier, 'mml_record:class')
        rethrow(err);
    end
end
if isstruct(x)
    names = fieldnames(x);
    for e = 1:numel(x)
        for f = 1:numel(names)
            y(e).(names{f}) = stubs_recordable(x(e).(names{f}));
        end
    end
elseif iscell(x)
    for e = 1:numel(x)
        y{e} = stubs_recordable(x{e});
    end
else
    y = struct('unrecordable', class(x));
end
end
