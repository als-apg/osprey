function node = record_entry(x, path)
%RECORD_ENTRY The writer node of one value; PATH names the value in errors.

cls = class(x);
if isa(x, 'mml_record_credential')
    node = record_object({'$credential'}, {record_text(x.Site)});
    return
end
if (isnumeric(x) || islogical(x)) && any(strcmp(cls, numeric_classes()))
    node = numeric_entry(x, cls);
    return
end
switch cls
    case 'char'
        node = record_object({'class', 'size', 'rows'}, ...
            {record_text('char'), record_ints(size(x)), record_texts(char_rows(x))});
        return
    case 'string'
        items = cell(1, numel(x));
        gone = ismissing(x);
        for i = 1:numel(x)
            if gone(i)
                items{i} = false;
            else
                items{i} = double(char(x(i)));
            end
        end
        node = record_object({'class', 'size', 'data'}, ...
            {record_text('string'), record_ints(size(x)), record_texts(items)});
        return
    case 'function_handle'
        node = handle_entry(x, path);
        return
    case 'struct'
        node = struct_entry(x, path);
        return
    case 'cell'
        items = cell(1, numel(x));
        for i = 1:numel(x)
            items{i} = record_entry(x{i}, sprintf('%s{%d}', path, i));
        end
        node = record_object({'class', 'size', 'data'}, ...
            {record_text('cell'), record_ints(size(x)), record_list(items)});
        return
    case 'containers.Map'
        node = map_entry(x, path);
        return
    case 'datetime'
        node = datetime_entry(x);
        return
end
if isobject(x) && isempty(metaclass(x))
    % An old-style object: its class name and the struct it is made of.
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));
    fields = struct(x);
    clear restore
    node = record_object({'class', 'size', 'name', 'struct'}, ...
        {record_text('object'), record_ints(size(x)), record_text(cls), ...
        record_entry(fields, path)});
    return
end
if isempty(path)
    path = '<root>';
end
error('mml_record:class', 'class %s at %s is not a class of the typed record', cls, path);
end

function names = numeric_classes()
names = {'double', 'single', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', ...
    'int64', 'uint64', 'logical'};
end

function node = numeric_entry(x, cls)
if issparse(x)
    [rows, cols, values] = find(x);
    keys = {'class', 'size', 'sparse', 'rows', 'cols', 'data'};
    vals = {record_text(cls), record_ints(size(x)), record_true(), record_ints(rows), ...
        record_ints(cols), record_hex(real_part(values))};
    if ~isreal(x)
        keys{end + 1} = 'imag';
        vals{end + 1} = record_hex(imag(values));
    end
else
    keys = {'class', 'size', 'data'};
    vals = {record_text(cls), record_ints(size(x)), record_hex(real_part(x))};
    if ~isreal(x)
        keys{end + 1} = 'imag';
        vals{end + 1} = record_hex(imag(x));
    end
end
node = record_object(keys, vals);
end

function y = real_part(x)
% The real part, as the same bits: real() of a real array would also do, but
% a real array is passed through untouched.
if isreal(x)
    y = x;
else
    y = real(x);
end
end

function rows = char_rows(x)
% One code-unit row per row of each page, pages in column-major order.
sz = size(x);
pages = prod(sz(3:end));
codes = double(reshape(x, sz(1), sz(2), pages));
codes = reshape(permute(codes, [1, 3, 2]), sz(1) * pages, sz(2));
rows = cell(1, size(codes, 1));
for i = 1:size(codes, 1)
    rows{i} = codes(i, :);
end
end

function node = handle_entry(h, path)
text = func2str(h);
if isempty(text) || text(1) ~= '@'
    text = ['@', text];
end
keys = {'class', 'size', 'handle'};
vals = {record_text('function_handle'), record_ints([1, 1]), record_text(text)};
info = functions(h);
if strcmp(info.type, 'anonymous') && isfield(info, 'workspace') && ~isempty(info.workspace)
    captured = info.workspace{1};
    if isstruct(captured) && ~isempty(fieldnames(captured))
        keys{end + 1} = 'workspace';
        vals{end + 1} = record_entry(captured, [path, '.workspace']);
    end
end
node = record_object(keys, vals);
end

function node = struct_entry(s, path)
fields = fieldnames(s);
elements = cell(1, numel(s));
for i = 1:numel(s)
    items = cell(1, numel(fields));
    for j = 1:numel(fields)
        if numel(s) == 1
            where = sprintf('%s.%s', path, fields{j});
        else
            where = sprintf('%s(%d).%s', path, i, fields{j});
        end
        items{j} = record_entry(s(i).(fields{j}), where);
    end
    elements{i} = record_list(items);
end
names = cell(1, numel(fields));
for j = 1:numel(fields)
    names{j} = double(fields{j});
end
node = record_object({'class', 'size', 'fields', 'elements'}, ...
    {record_text('struct'), record_ints(size(s)), record_texts(names), record_list(elements)});
end

function node = map_entry(m, path)
ks = keys(m);
vs = values(m);
keyNodes = cell(1, numel(ks));
valueNodes = cell(1, numel(ks));
for i = 1:numel(ks)
    keyNodes{i} = record_entry(ks{i}, sprintf('%s.keys{%d}', path, i));
    if ischar(ks{i})
        label = sprintf('''%s''', ks{i});
    else
        label = num2str(ks{i});
    end
    valueNodes{i} = record_entry(vs{i}, sprintf('%s(%s)', path, label));
end
node = record_object({'class', 'size', 'keytype', 'valuetype', 'keys', 'values'}, ...
    {record_text('containers.Map'), record_ints([1, 1]), record_text(m.KeyType), ...
    record_text(m.ValueType), record_list(keyNodes), record_list(valueNodes)});
end

function node = datetime_entry(d)
% Whole POSIX seconds and the fraction, per element. NaT is the quiet NaN
% 0x7ff8000000000000 in both, whatever bits MATLAB's own NaN has.
whole = dateshift(d, 'start', 'second');
secs = posixtime(whole);
frac = seconds(d - whole);
frac(isinf(secs)) = 0;
nat = isnat(d);
quiet = typecast(uint64(9221120237041090560), 'double');
secs(nat) = quiet;
frac(nat) = quiet;
node = record_object({'class', 'size', 'format', 'timezone', 'seconds', 'fraction'}, ...
    {record_text('datetime'), record_ints(size(d)), record_text(d.Format), ...
    record_text(d.TimeZone), record_hex(double(secs)), record_hex(double(frac))});
end
