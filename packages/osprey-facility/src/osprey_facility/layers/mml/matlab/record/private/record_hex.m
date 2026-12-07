function node = record_hex(x)
%RECORD_HEX The JSON list of an array's element bits, one hex string per element.
%   X is a real numeric or logical array. Each element becomes its bits as
%   lowercase hex digits, big-endian, full width, in column-major order. The
%   bits are taken with typecast, never through arithmetic, so -0 and every
%   NaN payload are kept as they are.
node.t = 'q';
n = numel(x);
if islogical(x)
    x = uint8(x);
end
if n == 0
    node.v = '';
    return
end
bytes = typecast(x(:), 'uint8');
width = numel(bytes) / n;
bytes = reshape(bytes, width, n);
[~, ~, endian] = computer;
if endian == 'L'
    bytes = flipud(bytes);
end
digits = zeros(2 * width, n);
digits(1:2:end, :) = double(bitshift(bytes, -4));
digits(2:2:end, :) = double(bitand(bytes, 15));
hexdigits = '0123456789abcdef';
node.v = reshape(hexdigits(digits + 1), 2 * width, n).';
end
