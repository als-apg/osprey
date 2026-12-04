function refusal = mml_record_refusal(err)
%MML_RECORD_REFUSAL The class and the path a refused value names, as data.
%
%   REFUSAL = MML_RECORD_REFUSAL(ERR) returns a 1x1 struct with the char
%   rows identifier (ERR.identifier), class and path. For the writer's
%   error mml_record:class ("class C at P is not ...") class is C and path
%   is P, the value path in the record ("<root>", ".field", "(2).field",
%   "{3}" and so on). For any other error, or a message of another form,
%   class and path are empty.
%
%   See also MML_RECORD_DUMPS, MML_RECORD_STATE.

refusal = struct('identifier', err.identifier, 'class', '', 'path', '');
if ~startsWith(err.identifier, 'mml_record:')
    return
end
found = regexp(err.message, '^class (\S+) at (.+?) is not ', 'tokens', 'once');
if numel(found) == 2
    refusal.class = found{1};
    refusal.path = found{2};
end
end
