function text = record_emit(node)
%RECORD_EMIT The canonical JSON text of a writer node, ending with one newline.
%   The layout is Python's json.dumps(doc, indent=1, sort_keys=True,
%   ensure_ascii=True) plus a newline: one space of indent per level, keys
%   sorted by code point, every list item and key on its own line.

lines = cell(1, 1024);
count = 0;
emit(node, 0, '', '');
text = [strjoin(lines(1:count), newline), newline];

    function add(line)
        if count == numel(lines)
            lines{2 * count} = [];
        end
        count = count + 1;
        lines{count} = line;
    end

    function emit(nd, level, prefix, suffix)
        % PREFIX is the line start (indent and key), SUFFIX the "," after it.
        inner = blanks(level + 1);
        switch nd.t
            case 'o'
                if isempty(nd.k)
                    add([prefix, '{}', suffix]);
                    return
                end
                [keys, order] = sort(nd.k);
                values = nd.v(order);
                add([prefix, '{']);
                for i = 1:numel(keys)
                    emit(values{i}, level + 1, [inner, quote(double(keys{i})), ': '], ...
                        comma(i, numel(keys)));
                end
                add([blanks(level), '}', suffix]);
            case 'a'
                if isempty(nd.v)
                    add([prefix, '[]', suffix]);
                    return
                end
                add([prefix, '[']);
                for i = 1:numel(nd.v)
                    emit(nd.v{i}, level + 1, inner, comma(i, numel(nd.v)));
                end
                add([blanks(level), ']', suffix]);
            case 'S'
                if isempty(nd.v)
                    add([prefix, '[]', suffix]);
                    return
                end
                add([prefix, '[']);
                for i = 1:numel(nd.v)
                    item = nd.v{i};
                    if islogical(item)
                        add([inner, 'null', comma(i, numel(nd.v))]);
                    else
                        add([inner, quote(item), comma(i, numel(nd.v))]);
                    end
                end
                add([blanks(level), ']', suffix]);
            case 'q'
                n = size(nd.v, 1);
                if n == 0
                    add([prefix, '[]', suffix]);
                    return
                end
                add([prefix, '[']);
                commas = repmat(',', n, 1);
                commas(n) = ' ';
                block = [repmat([inner, '"'], n, 1), nd.v, repmat('"', n, 1), commas];
                rows = num2cell(block, 2);
                rows{n} = rows{n}(1:end - 1);
                for i = 1:n
                    add(rows{i});
                end
                add([blanks(level), ']', suffix]);
            case 'i'
                if isempty(nd.v)
                    add([prefix, '[]', suffix]);
                    return
                end
                add([prefix, '[']);
                for i = 1:numel(nd.v)
                    add([inner, sprintf('%d', nd.v(i)), comma(i, numel(nd.v))]);
                end
                add([blanks(level), ']', suffix]);
            case 's'
                add([prefix, quote(nd.v), suffix]);
            case 'b'
                add([prefix, 'true', suffix]);
        end
    end
end

function c = comma(i, n)
if i < n
    c = ',';
else
    c = '';
end
end

function text = quote(units)
%QUOTE A JSON string literal of UTF-16 code units, pure ASCII.
units = double(units);
plain = units >= 32 & units <= 126 & units ~= 34 & units ~= 92;
if all(plain)
    text = ['"', char(units), '"'];
    return
end
parts = cell(1, numel(units));
for i = 1:numel(units)
    u = units(i);
    if plain(i)
        parts{i} = char(u);
        continue
    end
    switch u
        case 34
            parts{i} = '\"';
        case 92
            parts{i} = '\\';
        case 8
            parts{i} = '\b';
        case 12
            parts{i} = '\f';
        case 10
            parts{i} = '\n';
        case 13
            parts{i} = '\r';
        case 9
            parts{i} = '\t';
        otherwise
            parts{i} = sprintf('\\u%04x', u);
    end
end
text = ['"', parts{:}, '"'];
end
