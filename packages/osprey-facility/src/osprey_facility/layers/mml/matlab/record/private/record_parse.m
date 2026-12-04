function tree = record_parse(text)
%RECORD_PARSE The JSON tree of a record in canonical form.
%
%   The reader takes the canonical form only (see MML_RECORD_DUMPS): one
%   token per line, one space of indent per level, "," at the end of every
%   item but the last. It reads the record line by line, which keeps long
%   lists of element bits fast. Anything else stops it with error
%   mml_record:format and the line number.
%
%   Tree: a JSON object is a 1x1 struct with fields k (the keys, a cellstr)
%   and v (the values, a cell); a list is a 1xN cell; a string is a row of
%   UTF-16 code units (char); a number is a double; true is logical true;
%   null is struct([]).

text = char(text(:).');
if isempty(text) || text(end) ~= newline
    error('mml_record:format', 'a record ends with exactly one newline');
end
lines = strsplit(text(1:end - 1), newline, 'CollapseDelimiters', false);
count = numel(lines);
indent = zeros(1, count);
content = cell(1, count);
comma = false(1, count);
% closer(row) is the first line after ROW that is indented as ROW or less, or 0
% when there is none: where the container a line opens must close. One pass
% finds it for every line: PENDING holds the lines not yet closed, each
% indented more than the one before it, and a line closes every one of them
% that is indented as it is or more.
closer = zeros(1, count);
pending = zeros(1, count);
depth = 0;
for row = 1:count
    line = lines{row};
    first = find(line ~= ' ', 1);
    if isempty(first)
        fail(row, 'is empty');
    end
    indent(row) = first - 1;
    while depth > 0 && indent(pending(depth)) >= indent(row)
        closer(pending(depth)) = row;
        depth = depth - 1;
    end
    depth = depth + 1;
    pending(depth) = row;
    if line(end) == ','
        comma(row) = true;
        line = line(1:end - 1);
    end
    content{row} = line(first:end);
end

[tree, after] = parse(1, 0, content{1});
if after <= count
    fail(after, 'follows the end of the document');
end
if comma(count)
    fail(count, 'ends the document with ","');
end

    function [value, next] = parse(at, level, token)
        % The value whose first token TOKEN is on line AT; NEXT is the line after it.
        switch token
            case '{'
                [value, next] = object(at, level);
            case '['
                [value, next] = list(at, level);
            case '{}'
                value = struct('k', {{}}, 'v', {{}});
                next = at + 1;
            case '[]'
                value = cell(1, 0);
                next = at + 1;
            case 'true'
                value = true;
                next = at + 1;
            case 'null'
                value = struct([]);
                next = at + 1;
            otherwise
                if token(1) == '"'
                    value = unquote(token, at);
                elseif ~isempty(regexp(token, '^(0|[1-9][0-9]*)$', 'once'))
                    value = sscanf(token, '%lu');
                    value = double(value);
                else
                    fail(at, 'holds no value of the record');
                end
                next = at + 1;
        end
    end

    function [value, next] = object(at, level)
        keys = {};
        values = {};
        ends = [];
        j = at + 1;
        while j <= count && indent(j) == level + 1
            parts = regexp(content{j}, '^"([^"\\]*)": (.+)$', 'tokens', 'once');
            if isempty(parts)
                fail(j, 'is not a key line');
            end
            if ~isempty(keys) && ~lessthan(keys{end}, parts{1})
                fail(j, 'breaks the key order');
            end
            keys{end + 1} = parts{1}; %#ok<AGROW>
            [values{end + 1}, j] = parse(j, level + 1, parts{2}); %#ok<AGROW>
            ends(end + 1) = j - 1; %#ok<AGROW>
        end
        closing(j, level, '}', ends);
        value = struct('k', {keys}, 'v', {values});
        next = j + 1;
    end

    function [value, next] = list(at, level)
        % The closing line is the first line after AT at this level or above.
        % A line that opens a list is at its level, so the table states it;
        % only a first line that is indented is not, and that one is scanned.
        if indent(at) == level
            stop = closer(at);
            if stop == 0
                stop = [];
            end
        else
            stop = at + find(indent(at + 1:end) <= level, 1);
        end
        if isempty(stop)
            fail(at, 'opens a list that is never closed');
        end
        items = content(at + 1:stop - 1);
        heads = cellfun(@(s) s(1), items);
        if ~isempty(items) && all(indent(at + 1:stop - 1) == level + 1) && all(heads == '"')
            % A flat list of strings: the bits of an array, rows, names.
            value = cell(1, numel(items));
            for i = 1:numel(items)
                value{i} = unquote(items{i}, at + i);
            end
            closing(stop, level, ']', at + 1:stop - 1);
            next = stop + 1;
            return
        end
        value = {};
        ends = [];
        j = at + 1;
        while j < stop
            if indent(j) ~= level + 1
                fail(j, 'is not indented as a list item');
            end
            [value{end + 1}, j] = parse(j, level + 1, content{j}); %#ok<AGROW>
            ends(end + 1) = j - 1; %#ok<AGROW>
        end
        closing(stop, level, ']', ends);
        next = stop + 1;
    end

    function closing(at, level, bracket, ends)
        if at > count || indent(at) ~= level || ~strcmp(content{at}, bracket)
            fail(min(at, count), sprintf('should close with "%s"', bracket));
        end
        if isempty(ends)
            fail(at, sprintf('closes an empty container, which is written on one line'));
        end
        if ~all(comma(ends(1:end - 1))) || comma(ends(end))
            fail(ends(end), 'has the separators out of place');
        end
    end

    function units = unquote(token, at)
        if numel(token) < 2 || token(end) ~= '"'
            fail(at, 'holds a string that is not closed');
        end
        body = token(2:end - 1);
        if ~any(body == '\') && ~any(body == '"')
            units = body;
            return
        end
        units = zeros(1, numel(body));
        n = 0;
        i = 1;
        while i <= numel(body)
            c = body(i);
            if c == '"'
                fail(at, 'holds an unescaped quote');
            end
            if c ~= '\'
                n = n + 1;
                units(n) = double(c);
                i = i + 1;
                continue
            end
            if i == numel(body)
                fail(at, 'ends a string with a backslash');
            end
            e = body(i + 1);
            i = i + 2;
            switch e
                case '"'
                    u = 34;
                case '\'
                    u = 92;
                case '/'
                    u = 47;
                case 'b'
                    u = 8;
                case 'f'
                    u = 12;
                case 'n'
                    u = 10;
                case 'r'
                    u = 13;
                case 't'
                    u = 9;
                case 'u'
                    digits = body(i:min(i + 3, end));
                    if numel(digits) ~= 4 || isempty(regexp(digits, '^[0-9a-fA-F]{4}$', 'once'))
                        fail(at, 'holds a broken \u escape');
                    end
                    u = hex2dec(digits);
                    i = i + 4;
                otherwise
                    fail(at, sprintf('holds the unknown escape \\%s', e));
            end
            n = n + 1;
            units(n) = u;
        end
        units = char(units(1:n));
    end

    function fail(at, what)
        error('mml_record:format', 'line %d of the record %s', at, what);
    end
end

function yes = lessthan(a, b)
% True when key A sorts before key B by code point.
n = min(numel(a), numel(b));
d = find(a(1:n) ~= b(1:n), 1);
if isempty(d)
    yes = numel(a) < numel(b);
else
    yes = a(d) < b(d);
end
end
