function failed = mml_record_selftest(out)
%MML_RECORD_SELFTEST Round trip of the typed record's value set through MATLAB.
%
%   FAILED = MML_RECORD_SELFTEST(OUT) writes the value set of the codec's
%   tests (test_mml_record.py, VALUE_SET) as one record, OUT/value_set.json,
%   with the MATLAB writer, reads it back with the MATLAB reader and checks
%   each value: isequaln, then class, shape, field order, -0, NaN payloads,
%   handle versus name, the integer classes and the empties one by one. It
%   then writes a record of many lists, OUT/many_lists.json, reads it back
%   and writes it again, and hands the reader each text of a set that is in
%   another form than the canonical one. It writes the result of every
%   check and what the reader said to each such text to OUT/selftest.txt,
%   and the SHA-256 of each source file the fixture depends on to
%   OUT/sources.sha256. It returns the number of failed checks and stops
%   with an error when there is one, so a batch run exits non-zero.
%
%   The four files are this folder's fixture. test_mml_record_fixture.py
%   holds value_set.json byte-equal to the codec's dumps of the same values
%   and fails "fixture is stale, re-run the self-test" when a listed source
%   changed. To refresh the fixture, run in a fresh MATLAB
%
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/record')
%       addpath('<package>/tests/osprey_facility_tests/fixtures/mml_record')
%       mml_record_selftest('<output folder>')
%
%   and copy the four files here.
%
%   Two values of the codec's set cannot exist in MATLAB and are replaced
%   here and in the Python test alike:
%   - sparse_double: MATLAB never stores a zero in a sparse array, so the
%     stored -0 at (1,3) is the smallest negative subnormal (bits
%     8000000000000001) instead;
%   - datetime_empty: a datetime always has a display format, so its Format
%     is 'dd-MMM-uuuu HH:mm:ss' instead of empty.

here = fileparts(mfilename('fullpath'));
recordDir = fileparts(which('mml_record_dumps'));
if isempty(recordDir)
    error('mml_record_selftest:path', 'the record folder is not on the path');
end
if ~exist(out, 'dir')
    mkdir(out);
end

[names, members] = value_set();
v = cell2struct(members(:), names(:), 1);
file = fullfile(out, 'value_set.json');
mml_record_write(file, v);
r = mml_record_read(file);

results = {};
check('the record reads back as a 1x1 struct', isstruct(r) && isequal(size(r), [1, 1]));
check('the record keeps the order of the values', isequal(fieldnames(r), names(:)));
for i = 1:numel(names)
    name = names{i};
    if ~isfield(r, name)
        check(['isequaln ', name], false, 'missing');
        continue
    end
    a = v.(name);
    b = r.(name);
    check(['class ', name], strcmp(class(a), class(b)), class(b));
    check(['shape ', name], isequal(size(a), size(b)), mat2str(size(b)));
    switch name
        case 'anonymous'
            % Two anonymous functions are never isequal; text and captured values are.
            fa = functions(a);
            fb = functions(b);
            check(['isequaln ', name], strcmp(func2str(a), func2str(b)) ...
                && isequaln(fa.workspace{1}, fb.workspace{1}));
            check('the anonymous function computes with the captured value', b(1) == 3);
        case {'map_char', 'map_double', 'map_empty'}
            % containers.Map is a handle; isequal compares no content.
            check(['isequaln ', name], strcmp(a.KeyType, b.KeyType) ...
                && strcmp(a.ValueType, b.ValueType) && isequaln(keys(a), keys(b)) ...
                && isequaln(values(a), values(b)));
        otherwise
            check(['isequaln ', name], isequaln(a, b));
    end
    if isnumeric(a) || islogical(a)
        check(['bits ', name], same_bits(a, b));
        check(['complexity ', name], isreal(a) == isreal(b));
        check(['sparsity ', name], issparse(a) == issparse(b));
    end
end

% -0, NaN payloads and infinities, by their bits.
check('-0 double', isequal(bits(r.double_row(2)), {'8000000000000000'}));
check('-0 single', isequal(bits(r.single_row(2)), {'80000000'}));
check('-0 in a complex real part', isequal(bits(real(r.complex_double(2))), {'8000000000000000'}));
check('NaN payloads double', isequal(bits(r.double_nan), ...
    {'7ff8000000000000', '7ff8000000000001', '7ff0000000000001'}));
check('NaN payloads single', isequal(bits(r.single_nan), {'7fc00000', '7fc00001'}));
check('infinities', isequal(r.double_row(4:5), [Inf, -Inf]));
check('complex with zero imaginary part stays complex', ~isreal(r.complex_zero_imag));
check('complex int16', isequal(r.complex_int16, complex(int16([1, -1]), int16([-32768, 2]))));
check('column-major N-D order', r.nd_double(2, 1, 1) == 12 && r.nd_double(1, 2, 1) == 4);
check('sparse stored elements in find order', isequal(find(r.sparse_double).', [2, 7, 9]));

% Integer classes at their limits.
ints = {'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'};
for i = 1:numel(ints)
    x = r.(ints{i});
    check(['integer class ', ints{i}], isa(x, ints{i}) ...
        && x(1) == intmin(ints{i}) && x(end) == intmax(ints{i}));
end
check('logical', islogical(r.logical) && isequal(r.logical, logical([1, 0; 0, 1])));

% Handle versus name.
check('a handle reads back as a function handle', isa(r.handle, 'function_handle') ...
    && strcmp(func2str(r.handle), 'sin'));
check('a name reads back as a char', ischar(r.name) && strcmp(r.name, 'sin'));

% Field order.
check('field order of a struct', isequal(fieldnames(r.struct_ordered), {'b'; 'a'}));
check('field order of a struct array', isequal(fieldnames(r.struct_array), {'Name'; 'Value'}));
check('field order of an object', isequal(fieldnames(struct_of(r.object)), {'Family'; 'Index'}));

% Chars with padding and beyond ASCII.
check('char padding kept', isequal(r.char_padded, ['ab '; 'cde']));
check('char code units', isequal(double(r.char_non_ascii), double(v.char_non_ascii)));
check('a missing string', ismissing(r.string(3)) && strlength(r.string(2)) == 0);

% Empties with their class and shape.
empties = {'char_empty_0x0', [0, 0]; 'char_empty_1x0', [1, 0]; 'char_empty_3x0', [3, 0]; ...
    'string_empty', [0, 0]; 'struct_empty', [0, 0]; 'cell_empty', [0, 3]; ...
    'sparse_empty', [0, 0]; 'datetime_empty', [0, 0]};
for i = 1:size(empties, 1)
    x = r.(empties{i, 1});
    check(['empty ', empties{i, 1}], isempty(x) && isequal(size(x), empties{i, 2}) ...
        && strcmp(class(x), class(v.(empties{i, 1}))));
end
check('empty struct keeps its fields', isequal(fieldnames(r.struct_empty), {'a'; 'b'}));
check('struct with no fields', isempty(fieldnames(r.struct_no_fields)) ...
    && isequal(size(r.struct_no_fields), [1, 1]));
check('empty map', r.map_empty.Count == 0 && strcmp(r.map_empty.KeyType, 'char'));

% datetime and the marker.
check('datetime format and zone', strcmp(r.datetime.Format, v.datetime.Format) ...
    && strcmp(r.datetime.TimeZone, 'UTC') && isnat(r.datetime(2)) && isinf(r.datetime(3)));
check('the credential marker', isa(r.credential, 'mml_record_credential') ...
    && strcmp(r.credential.Site, 'site-01'));

% The reader's value writes the same bytes again.
check('the read value writes the same bytes', strcmp(mml_record_dumps(r), file_text(file)));

% A class outside the list stops the writer, names it and leaves no file.
refused = fullfile(out, 'refused.json');
try
    mml_record_write(refused, struct('a', {{1, table()}}));
    check('an unlisted class is refused', false, 'written');
catch err
    check('an unlisted class is refused', strcmp(err.identifier, 'mml_record:class') ...
        && contains(err.message, 'table') && contains(err.message, '.a{2}') ...
        && ~exist(refused, 'file'), err.message);
end

% A record of many lists reads back equal and writes the same bytes.
many = many_lists();
manyFile = fullfile(out, 'many_lists.json');
mml_record_write(manyFile, many);
back = mml_record_read(manyFile);
check('a record of many lists reads back equal', isequaln(many, back));
check('a record of many lists writes the same bytes', ...
    strcmp(mml_record_dumps(back), file_text(manyFile)));

% A text in another form stops the reader, and the reader names the line.
bad = malformed();
refusals = cell(size(bad, 1), 1);
for i = 1:size(bad, 1)
    try
        mml_record_loads(bad{i, 2});
        refusals{i} = 'read';
    catch err
        refusals{i} = [err.identifier, ' ', err.message];
    end
    check(['refused ', bad{i, 1}], ~strcmp(refusals{i}, 'read'), refusals{i});
end

write_sources(fullfile(out, 'sources.sha256'), here, recordDir);
failed = sum(~cellfun(@(c) c{1}, results));
fid = fopen(fullfile(out, 'selftest.txt'), 'w');
fprintf(fid, '# The record self-test. Written by mml_record_selftest.m; do not edit.\n');
fprintf(fid, 'matlab: %s\n', version);
for i = 1:numel(results)
    if results{i}{1}
        fprintf(fid, 'pass %s\n', results{i}{2});
    else
        fprintf(fid, 'FAIL %s: %s\n', results{i}{2}, results{i}{3});
    end
end
for i = 1:size(bad, 1)
    fprintf(fid, 'refusal %s: %s\n', bad{i, 1}, refusals{i});
end
fprintf(fid, 'checks: %d\nfailed: %d\n', numel(results), failed);
fclose(fid);
if failed > 0
    error('mml_record_selftest:failed', '%d of %d checks failed (see selftest.txt)', ...
        failed, numel(results));
end

    function check(what, ok, detail)
        if nargin < 3
            detail = '';
        end
        results{end + 1} = {logical(ok), what, detail};
    end
end

function [names, values] = value_set()
% The codec tests' VALUE_SET, in its order, as MATLAB values.
d = @(hex) typecast(hex, 'double');
names = {};
values = {};
add('double_row', [1, d(0x8000000000000000u64), 0.5, Inf, -Inf]);
add('double_nan', d([0x7FF8000000000000u64, 0x7FF8000000000001u64, 0x7FF0000000000001u64]));
add('single_row', [single(1), typecast(0x80000000u32, 'single'), single(3.25)]);
add('single_nan', typecast([0x7FC00000u32, 0x7FC00001u32], 'single'));
add('int8', int8([-128, -1, 0, 127]));
add('uint8', uint8([0, 255]));
add('int16', int16([-32768, 32767]));
add('uint16', uint16([0, 65535]));
add('int32', [intmin('int32'), intmax('int32')]);
add('uint32', [uint32(0), intmax('uint32')]);
add('int64', [intmin('int64'), intmax('int64')]);
add('uint64', [uint64(0), intmax('uint64')]);
add('logical', logical([1, 0; 0, 1]));
add('complex_double', complex([1, d(0x8000000000000000u64)], [2, -1]));
add('complex_zero_imag', complex(1, 0));
add('complex_int16', complex(int16([1, -1]), int16([-32768, 2])));
[i, j, k] = ndgrid(0:1, 0:2, 0:3);
add('nd_double', i * 12 + j * 4 + k);
add('sparse_double', sparse([2, 1, 3], [1, 3, 3], [5, d(0x8000000000000001u64), 7], 3, 4));
add('sparse_complex', sparse(1, 2, complex(1, -1), 2, 2));
add('sparse_logical', sparse(logical([1, 0; 0, 1])));
add('sparse_empty', sparse(0, 0));
add('char_row', 'Monitor');
add('char_padded', ['ab '; 'cde']);
add('char_nd', cat(3, 'ab', 'cd'));
add('char_non_ascii', char([233, 32, 34, 113, 34, 32, 92, 32, 9, 10, 0, 32, ...
    55357, 56832, 32, 55296]));
add('char_empty_0x0', char(zeros(0, 0)));
add('char_empty_1x0', char(zeros(1, 0)));
add('char_empty_3x0', char(zeros(3, 0)));
s = ["x", "", "", string(char([55357, 56832]))];
s(3) = missing;
add('string', s);
add('string_empty', strings(0, 0));
add('handle', @sin);
add('name', 'sin');
add('anonymous', captured_function(2));
add('struct_ordered', struct('b', 1, 'a', 'x'));
add('struct_array', struct('Name', {'one', 'two'}, 'Value', {1, 2}));
add('struct_empty', struct('a', {}, 'b', {}));
add('struct_no_fields', struct());
add('cell', {'a'; {3}});
add('cell_empty', cell(0, 3));
m = containers.Map('KeyType', 'char', 'ValueType', 'any');
m('alpha') = 1;
m('beta') = 'b';
add('map_char', m);
m = containers.Map('KeyType', 'double', 'ValueType', 'double');
m(1) = 10;
m(2.5) = 20;
add('map_double', m);
add('map_empty', containers.Map('KeyType', 'char', 'ValueType', 'any'));
t = datetime([1.7e9, NaN, Inf], 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC') ...
    + seconds([0.125, 0, 0]);
t.Format = 'yyyy-MM-dd HH:mm:ss.SSS';
add('datetime', t);
e = datetime.empty(0, 0);
e.Format = 'dd-MMM-uuuu HH:mm:ss';
add('datetime_empty', e);
add('object', AccObj('BPM', 3));
add('credential', mml_record_credential('site-01'));

    function add(name, value)
        names{end + 1} = name;
        values{end + 1} = value;
    end
end

function value = many_lists()
% A record of many lists: a row of structs, each with a name, a matrix and a
% cell that holds a text, an integer and an empty cell.
count = 60;
value = cell(1, count);
for n = 1:count
    value{n} = struct('Name', sprintf('item-%03d', n), 'M', reshape(n + (0:5), 2, 3), ...
        'Parts', {{sprintf('p%d', n), uint16(n), {}}});
end
end

function cases = malformed()
% Texts the reader refuses, by name: the lines of a text in another form than
% the canonical one. Most open, hold or close a list out of place.
cases = {
    'a list never closed', {'[', ' "a"'}
    'a nested list never closed', {'{', ' "a": [', '  "x",', '  "y"'}
    'a list closed by a brace', {'[', ' "a"', '}'}
    'a list closed above its level', {'{', ' "a": [', '  "x"', '}'}
    'a list in an object in a list closed above its level', ...
        {'[', ' {', '  "k": [', '   "x"', ' }', ']'}
    'an item indented too deep', {'[', '  "a"', ']'}
    'an item indented too deep after a list', {'[', ' [', '  "a"', ' ],', '   "b"', ']'}
    'an empty list on two lines', {'[', ']'}
    'a missing comma in a list of strings', {'[', ' "a"', ' "b"', ']'}
    'a comma after the last string', {'[', ' "a",', ' "b",', ']'}
    'a missing comma between two lists', ...
        {'[', ' [', '  "a"', ' ]', ' [', '  "b"', ' ]', ']'}
    'a line after the document', {'[', ' "a"', ']', '"x"'}
    'a comma after the document', {'[', ' "a"', '],'}
    'an indented first line never closed', {' [', '  "a"', ' ]'}
    'an indented first line with a deep item', {' [', '  "a"', ']'}
    'an indented first line closed at the margin', {' [', ' "a"', ']'}
    'an empty line in a list', {'[', '', ']'}
    'a string in a list that is not closed', {'[', ' "a', ']'}
    'a number with a leading zero in a list', {'[', ' 07', ']'}
    };
for n = 1:size(cases, 1)
    cases{n, 2} = [strjoin(cases{n, 2}, newline), newline];
end
end

function h = captured_function(k)
h = @(x)x+k;
end

function s = struct_of(obj)
state = warning('off', 'all');
s = struct(obj);
warning(state);
end

function b = bits(x)
% The bits of each element as lowercase hex, big-endian.
x = x(:);
bytes = reshape(typecast(x, 'uint8'), [], numel(x));
b = cell(1, numel(x));
for n = 1:numel(x)
    b{n} = lower(reshape(dec2hex(flipud(bytes(:, n)), 2).', 1, []));
end
end

function yes = same_bits(a, b)
if issparse(a)
    [ra, ca, va] = find(a);
    [rb, cb, vb] = find(b);
    yes = isequal(ra, rb) && isequal(ca, cb) && same_bits(full(va), full(vb));
    return
end
if islogical(a)
    yes = isequal(a, b);
    return
end
yes = isequal(bits(real(a)), bits(real(b))) && isequal(bits(imag(a)), bits(imag(b)));
end

function text = file_text(file)
fid = fopen(file, 'r');
text = char(fread(fid, inf, '*uint8').');
fclose(fid);
end

function write_sources(path, here, recordDir)
% The SHA-256 of every source file the fixture depends on, by its path in the package.
record = 'src/osprey_facility/layers/mml/matlab/record';
fixture = 'tests/osprey_facility_tests/fixtures/mml_record';
files = {};
for name = {'mml_record_credential.m', 'mml_record_dumps.m', 'mml_record_loads.m', ...
        'mml_record_read.m', 'mml_record_write.m'}
    files(end + 1, :) = {fullfile(recordDir, name{1}), [record, '/', name{1}]}; %#ok<AGROW>
end
helpers = dir(fullfile(recordDir, 'private', 'record_*.m'));
for n = 1:numel(helpers)
    files(end + 1, :) = {fullfile(recordDir, 'private', helpers(n).name), ...
        [record, '/private/', helpers(n).name]}; %#ok<AGROW>
end
files(end + 1, :) = {fullfile(here, 'mml_record_selftest.m'), [fixture, '/mml_record_selftest.m']};
files(end + 1, :) = {fullfile(here, '@AccObj', 'AccObj.m'), [fixture, '/@AccObj/AccObj.m']};
[~, order] = sort(files(:, 2));
files = files(order, :);
fid = fopen(path, 'w');
for n = 1:size(files, 1)
    fprintf(fid, '%s  %s\n', sha256(files{n, 1}), files{n, 2});
end
fclose(fid);
end

function hex = sha256(file)
fid = fopen(file, 'r');
bytes = fread(fid, inf, '*uint8');
fclose(fid);
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(bytes, 'int8'));
digest = typecast(md.digest(), 'uint8');
hex = lower(reshape(dec2hex(digest, 2).', 1, []));
end
