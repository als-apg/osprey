function value = mml_record_loads(text)
%MML_RECORD_LOADS The value a typed record holds.
%
%   VALUE = MML_RECORD_LOADS(TEXT) reads the record TEXT (a char row, or the
%   file's bytes as uint8) and returns the MATLAB value it states, of the
%   class, size and content written: numeric bits exactly, chars with their
%   padding, a string's missing elements, a function name as a char and a
%   handle as a handle, struct fields in order, containers.Map, datetime,
%   old-style objects (their class must be on the path) and the credential
%   marker as an MML_RECORD_CREDENTIAL.
%
%   The reader takes the canonical form only, the bytes MML_RECORD_DUMPS and
%   osprey_facility.layers.mml.record write. A text in any other form stops
%   it with error mml_record:format, naming the line or the value path; a
%   class outside the record's list stops it with error mml_record:class.
%
%   See also MML_RECORD_READ, MML_RECORD_DUMPS.

if isa(text, 'uint8')
    if any(text > 127)
        error('mml_record:format', 'a record is pure ASCII');
    end
    text = char(text);
end
tree = record_parse(text);
if ~isstruct(tree) || ~isequal(tree.k, {'record', 'value'})
    error('mml_record:format', 'a record is an object with the keys record and value');
end
if ~strcmp(tree.v{1}, 'osprey-mml-record/1')
    error('mml_record:format', 'the record has the format %s, not osprey-mml-record/1', ...
        char(tree.v{1}));
end
value = record_value(tree.v{2}, '');
end
