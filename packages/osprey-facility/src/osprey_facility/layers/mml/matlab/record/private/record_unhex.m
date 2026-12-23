function x = record_unhex(items, cls, where)
%RECORD_UNHEX The column of elements of class CLS whose bits ITEMS lists as hex.
%   ITEMS is a cell of char rows, one per element: lowercase hex digits,
%   big-endian, full width. The bits become the elements with typecast,
%   never through arithmetic, so -0 and every NaN payload come back as
%   they were written.
widths = struct('double', 8, 'single', 4, 'int8', 1, 'uint8', 1, 'int16', 2, ...
    'uint16', 2, 'int32', 4, 'uint32', 4, 'int64', 8, 'uint64', 8, 'logical', 1);
width = widths.(cls);
if ~iscell(items)
    error('mml_record:format', 'the entry at %s has bits that are not a list', where);
end
n = numel(items);
if n == 0
    if strcmp(cls, 'logical')
        x = false(0, 1);
    else
        x = zeros(0, 1, cls);
    end
    return
end
if ~all(cellfun(@(s) ischar(s) && numel(s) == 2 * width, items))
    error('mml_record:format', 'the entry at %s has %s bits that are not %d hex digits', ...
        where, cls, 2 * width);
end
digits = double(vertcat(items{:}));
values = digits - 48;
letters = digits >= 97 & digits <= 102;
values(letters) = digits(letters) - 87;
if any(values(:) < 0 | values(:) > 15 | (digits(:) > 57 & ~letters(:)))
    error('mml_record:format', 'the entry at %s has bits that are not lowercase hex', where);
end
bytes = uint8(16 * values(:, 1:2:end) + values(:, 2:2:end));
[~, ~, endian] = computer;
if endian == 'L'
    bytes = fliplr(bytes);
end
bytes = reshape(bytes.', [], 1);
if strcmp(cls, 'logical')
    if any(bytes > 1)
        error('mml_record:format', 'the entry at %s has a logical that is not 00 or 01', where);
    end
    x = logical(bytes);
else
    x = typecast(bytes, cls);
end
end
