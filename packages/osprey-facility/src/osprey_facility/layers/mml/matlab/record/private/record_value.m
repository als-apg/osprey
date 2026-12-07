function x = record_value(entry, path)
%RECORD_VALUE The MATLAB value of one entry of a parsed record (see RECORD_PARSE).
%   PATH names the entry in errors, as the writer names it.

where = path;
if isempty(where)
    where = '<root>';
end
if ~is_object(entry)
    bad(where, 'is not an entry');
end
if isequal(entry.k, {'$credential'})
    x = mml_record_credential(char(text_of(entry.v{1}, where)));
    return
end
cls = char(text_of(field(entry, 'class', where), where));
sz = size_of(field(entry, 'size', where), where);
switch cls
    case {'double', 'single', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', ...
            'int64', 'uint64', 'logical'}
        x = numeric_value(entry, cls, sz, where);
    case 'char'
        expect(entry, {'class', 'rows', 'size'}, where);
        x = char_value(field(entry, 'rows', where), sz, where);
    case 'string'
        expect(entry, {'class', 'data', 'size'}, where);
        items = list_of(field(entry, 'data', where), prod(sz), where);
        x = strings(sz);
        for i = 1:numel(items)
            if isstruct(items{i})
                x(i) = missing;
            else
                x(i) = string(char(text_of(items{i}, where)));
            end
        end
    case 'function_handle'
        if isfield_of(entry, 'workspace')
            expect(entry, {'class', 'handle', 'size', 'workspace'}, where);
            captured = record_value(field(entry, 'workspace', where), [path, '.workspace']);
            x = record_handle(char(text_of(field(entry, 'handle', where), where)), captured);
        else
            expect(entry, {'class', 'handle', 'size'}, where);
            x = record_handle(char(text_of(field(entry, 'handle', where), where)));
        end
        if ~isequal(sz, [1, 1])
            bad(where, 'is a function handle that is not 1x1');
        end
    case 'struct'
        expect(entry, {'class', 'elements', 'fields', 'size'}, where);
        x = struct_value(entry, sz, path, where);
    case 'cell'
        expect(entry, {'class', 'data', 'size'}, where);
        items = list_of(field(entry, 'data', where), prod(sz), where);
        x = cell(sz);
        for i = 1:numel(items)
            x{i} = record_value(items{i}, sprintf('%s{%d}', path, i));
        end
    case 'containers.Map'
        expect(entry, {'class', 'keys', 'keytype', 'size', 'values', 'valuetype'}, where);
        x = map_value(entry, path, where);
    case 'datetime'
        expect(entry, {'class', 'format', 'fraction', 'seconds', 'size', 'timezone'}, where);
        x = datetime_value(entry, sz, where);
    case 'object'
        expect(entry, {'class', 'name', 'size', 'struct'}, where);
        name = char(text_of(field(entry, 'name', where), where));
        fields = record_value(field(entry, 'struct', where), path);
        if ~isstruct(fields) || ~isequal(size(fields), sz)
            bad(where, 'is an object whose struct does not have its size');
        end
        x = record_old_object(name, fields, where);
    otherwise
        error('mml_record:class', 'class %s at %s is not a class of the typed record', ...
            cls, where);
end
end

function x = numeric_value(entry, cls, sz, where)
complexity = isfield_of(entry, 'imag');
if isfield_of(entry, 'sparse')
    keys = {'class', 'cols', 'data', 'rows', 'size', 'sparse'};
    if complexity
        keys = [keys, {'imag'}];
    end
    expect(entry, sort(keys), where);
    if ~islogical(field(entry, 'sparse', where)) || ~any(strcmp(cls, {'double', 'logical'})) ...
            || numel(sz) ~= 2
        bad(where, 'is a sparse entry of a class or size MATLAB does not store sparse');
    end
    rows = ints_of(field(entry, 'rows', where), where);
    cols = ints_of(field(entry, 'cols', where), where);
    re = record_unhex(field(entry, 'data', where), cls, where);
    if ~isequal(numel(rows), numel(cols), numel(re))
        bad(where, 'has rows, cols and data of different lengths');
    end
    if complexity
        values = complex(re, record_unhex(field(entry, 'imag', where), cls, where));
    else
        values = re;
    end
    x = sparse(rows(:), cols(:), values(:), sz(1), sz(2));
    if nnz(x) ~= numel(values)
        bad(where, 'lists a stored element MATLAB cannot store (a zero or a duplicate)');
    end
    return
end
if complexity
    expect(entry, {'class', 'data', 'imag', 'size'}, where);
else
    expect(entry, {'class', 'data', 'size'}, where);
end
re = record_unhex(field(entry, 'data', where), cls, where);
if numel(re) ~= prod(sz)
    bad(where, 'lists a number of elements its size does not have');
end
if complexity
    if strcmp(cls, 'logical')
        bad(where, 'is a complex logical');
    end
    im = record_unhex(field(entry, 'imag', where), cls, where);
    x = complex(re, im);
else
    x = re;
end
x = reshape(x, sz);
end

function x = char_value(rows, sz, where)
pages = prod(sz(3:end));
rows = list_of(rows, sz(1) * pages, where);
codes = zeros(numel(rows), sz(2));
for i = 1:numel(rows)
    units = text_of(rows{i}, where);
    if numel(units) ~= sz(2)
        bad(where, sprintf('has char row %d of length %d, not %d', i, numel(units), sz(2)));
    end
    codes(i, :) = double(units);
end
codes = permute(reshape(codes, sz(1), pages, sz(2)), [1, 3, 2]);
x = char(reshape(codes, sz));
end

function s = struct_value(entry, sz, path, where)
names = list_of(field(entry, 'fields', where), [], where);
fields = cell(numel(names), 1);
for j = 1:numel(names)
    fields{j} = char(text_of(names{j}, where));
end
elements = list_of(field(entry, 'elements', where), prod(sz), where);
values = cell(numel(fields), numel(elements));
for i = 1:numel(elements)
    items = list_of(elements{i}, numel(fields), where);
    for j = 1:numel(fields)
        if numel(elements) == 1
            at = sprintf('%s.%s', path, fields{j});
        else
            at = sprintf('%s(%d).%s', path, i, fields{j});
        end
        values{j, i} = record_value(items{j}, at);
    end
end
s = reshape(cell2struct(values, fields, 1), sz);
end

function m = map_value(entry, path, where)
keytype = char(text_of(field(entry, 'keytype', where), where));
valuetype = char(text_of(field(entry, 'valuetype', where), where));
ks = list_of(field(entry, 'keys', where), [], where);
vs = list_of(field(entry, 'values', where), numel(ks), where);
m = containers.Map('KeyType', keytype, 'ValueType', valuetype);
for i = 1:numel(ks)
    key = record_value(ks{i}, sprintf('%s.keys{%d}', path, i));
    m(key) = record_value(vs{i}, sprintf('%s(%d)', path, i));
end
end

function d = datetime_value(entry, sz, where)
format = char(text_of(field(entry, 'format', where), where));
zone = char(text_of(field(entry, 'timezone', where), where));
secs = record_unhex(field(entry, 'seconds', where), 'double', where);
frac = record_unhex(field(entry, 'fraction', where), 'double', where);
if numel(secs) ~= prod(sz) || numel(frac) ~= prod(sz)
    bad(where, 'lists a number of datetimes its size does not have');
end
d = datetime(reshape(secs, sz), 'ConvertFrom', 'posixtime', 'TimeZone', zone) ...
    + seconds(reshape(frac, sz));
if ~isempty(format)
    d.Format = format;
end
end

% ------------------------------------------------------------------ the tree

function yes = is_object(node)
yes = isstruct(node) && isscalar(node) && isfield(node, 'k') && isfield(node, 'v');
end

function yes = isfield_of(entry, key)
yes = any(strcmp(entry.k, key));
end

function value = field(entry, key, where)
i = find(strcmp(entry.k, key), 1);
if isempty(i)
    bad(where, sprintf('has no "%s"', key));
end
value = entry.v{i};
end

function expect(entry, keys, where)
if ~isequal(entry.k, keys)
    bad(where, sprintf('has the keys %s, not %s', strjoin(entry.k, ' '), strjoin(keys, ' ')));
end
end

function units = text_of(node, where)
if ~ischar(node) || (~isempty(node) && ~isrow(node))
    bad(where, 'has a value that should be a string');
end
units = node;
end

function items = list_of(node, count, where)
if ~iscell(node)
    bad(where, 'has a value that should be a list');
end
if ~isempty(count) && numel(node) ~= count
    bad(where, sprintf('lists %d items, not %d', numel(node), count));
end
items = node;
end

function sz = size_of(node, where)
sz = ints_of(node, where);
if numel(sz) < 2 || (numel(sz) > 2 && sz(end) == 1)
    bad(where, 'has a size that is not a MATLAB size');
end
end

function values = ints_of(node, where)
items = list_of(node, [], where);
values = zeros(1, numel(items));
for i = 1:numel(items)
    if ~isnumeric(items{i}) || ~isscalar(items{i})
        bad(where, 'has a list that should hold integers');
    end
    values(i) = items{i};
end
end

function bad(where, what)
error('mml_record:format', 'the entry at %s %s', where, what);
end
