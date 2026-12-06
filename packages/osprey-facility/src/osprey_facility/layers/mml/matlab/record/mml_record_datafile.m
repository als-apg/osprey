function mml_record_datafile(out, file, maskTable)
%MML_RECORD_DATAFILE Record a data file: its variables, attributes and values.
%
%   MML_RECORD_DATAFILE(OUT, FILE, MASKTABLE) writes the typed record of the
%   data file FILE to the file OUT: a MAT file, or an ASCII matrix file that
%   load reads (a file whos('-file') does not read). The record is one 1x1
%   struct with the fields
%
%     format     the format of the file: '-v4', '-v6', '-v7' or '-v7.3' for a
%                MAT file, 'ascii' for an ASCII matrix file;
%     variables  one field per variable, in file order (the order load
%                returns them), each a 1x1 struct of the variable's
%                attributes as whos('-file') states them, then its value:
%                class (char), size (double row), global, sparse, complex
%                (logical), value. An ASCII file holds one variable, named
%                as load names it (the file name without its extension,
%                made a valid name), of class double, not global, not
%                sparse, not complex.
%
%   A MAT file that also holds variables of a class the record cannot
%   hold (a saved figure beside its data, say) is recorded in part: every
%   variable the record can hold is recorded, and the record has a third
%   field
%
%     omitted    one field per variable left out, in file order, each a
%                1x1 struct: class (char, as whos('-file') states it) and
%                cause (char, the message of the mml_record:class error
%                that variable gives, which names the class and the value
%                path .variables.<name>.value...).
%
%   The field is there only when a variable is left out, so the record of
%   a file the record holds whole is unchanged. A file with no variable the
%   record can hold stops the recorder with the error mml_record:class of
%   its first variable; no file is written. The path of FILE is not
%   recorded: the caller names OUT after it.
%
%   Masking (all three recorders): MASKTABLE is the path of a JSON object
%   site id -> secret. A char or string value is masked when its text holds
%   a secret plain (so also user:secret), URL-encoded (after %XX and +
%   decoding), or base64 (standard or URL-safe alphabet, of the secret
%   alone or behind any prefix such as user:). The whole char or string
%   value becomes MML_RECORD_CREDENTIAL(site), the first matching site in
%   sorted order. A struct field, cell element or containers.Map value is
%   masked in place; a map that cannot hold the marker, a function handle
%   or an old-style object that holds a secret is replaced whole. The
%   finished record is searched once more and the recorder refuses
%   (mml_record:credential) when a form is left, as in a field name.
%
%   See also MML_RECORD_STATE, MML_RECORD_LATTICE.

table = state_mask_table(maskTable);
if ~exist(file, 'file')
    error('mml_record:io', 'no data file %s', file);
end
unread = [];
try
    info = whos('-file', file);
catch unread
    info = [];
end
if isempty(info) && ~is_mat(file)
    value = struct('format', 'ascii', 'variables', []);
    value.variables = ascii_variables(file);
    state_finish(out, value, table);
    return
end
if ~isempty(unread)
    rethrow(unread);
end
format = mat_format(file);
loaded = load(file);
names = fieldnames(loaded);
variables = struct();
for i = 1:numel(names)
    w = info(strcmp({info.name}, names{i}));
    a = struct('class', w.class, 'size', double(w.size), 'global', logical(w.global), ...
        'sparse', logical(w.sparse), 'complex', logical(w.complex), 'value', []);
    a.value = loaded.(names{i});
    variables.(names{i}) = a;
end
value = struct('format', format, 'variables', []);
value.variables = variables;
try
    state_finish(out, value, table);
    return
catch whole
    if ~strcmp(whole.identifier, 'mml_record:class')
        rethrow(whole);
    end
end
% A variable the record cannot hold: record the others and name it.
kept = struct();
omitted = struct();
for i = 1:numel(names)
    a = variables.(names{i});
    cause = unrecordable(names{i}, a, table);
    if isempty(cause)
        kept.(names{i}) = a;
    else
        omitted.(names{i}) = struct('class', a.class, 'cause', cause.message);
    end
end
if isempty(fieldnames(kept))
    rethrow(whole);
end
value = struct('format', format, 'variables', [], 'omitted', []);
value.variables = kept;
value.omitted = omitted;
state_finish(out, value, table);
end

function cause = unrecordable(name, a, table)
% The mml_record:class error the variable NAME gives in the record, or [] when
% the record holds it. Masked first, as the whole record is.
cause = [];
probe = struct('variables', struct());
probe.variables.(name) = a;
try
    mml_record_dumps(state_mask(probe, table));
catch err
    if ~strcmp(err.identifier, 'mml_record:class')
        rethrow(err);
    end
    cause = err;
end
end

function format = mat_format(file)
% The MAT format from the header: text, then the type of the first element.
fid = fopen(file, 'r', 'l');
if fid < 0
    error('mml_record:io', 'cannot read the data file %s', file);
end
closer = onCleanup(@() fclose(fid));
header = fread(fid, 128, '*uint8').';
if numel(header) == 128 && strncmp(char(header), 'MATLAB 7.3 MAT-file', 19)
    format = '-v7.3';
elseif numel(header) == 128 && strncmp(char(header), 'MATLAB 5.0 MAT-file', 19)
    type = fread(fid, 1, '*uint32');
    if strcmp(char(header(127:128)), 'MI')
        type = swapbytes(type);
    end
    if isequal(double(type), 15)
        format = '-v7';
    else
        format = '-v6';
    end
else
    format = '-v4';
end
end

function tf = is_mat(file)
% True when FILE opens with a MAT header text (v5, v7, v7.3). A v4 MAT file has
% no header text; whos('-file') reads it.
fid = fopen(file, 'r', 'l');
if fid < 0
    error('mml_record:io', 'cannot read the data file %s', file);
end
closer = onCleanup(@() fclose(fid));
header = fread(fid, 19, '*uint8').';
tf = numel(header) == 19 && (strncmp(char(header), 'MATLAB 7.3 MAT-file', 19) || ...
    strncmp(char(header), 'MATLAB 5.0 MAT-file', 19));
end

function variables = ascii_variables(file)
% The one variable load makes of the ASCII matrix file FILE, named as load names it.
[name, v] = ascii_load(file);
if ~isa(v, 'double')
    error('mml_record:class', 'class %s at .variables.%s.value is not an ASCII matrix', class(v), name);
end
a = struct('class', 'double', 'size', double(size(v)), 'global', false, ...
    'sparse', logical(issparse(v)), 'complex', ~isreal(v), 'value', []);
a.value = v;
variables = struct();
variables.(name) = a;
end

function [ascii_name_, ascii_value_] = ascii_load(ascii_file_)
% load without an output names the variable as it does at the call site.
load(ascii_file_, '-ascii');
ascii_names_ = setdiff(who, {'ascii_file_'});
if numel(ascii_names_) ~= 1
    error('mml_record:io', 'the ASCII file %s did not load as one variable', ascii_file_);
end
ascii_name_ = ascii_names_{1};
ascii_value_ = eval(ascii_name_);
end
