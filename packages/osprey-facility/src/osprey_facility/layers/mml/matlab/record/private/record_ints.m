function node = record_ints(values)
%RECORD_INTS A JSON list of non-negative integers (a size, sparse rows or cols).
node.t = 'i';
node.v = double(values(:).');
end
