function node = record_texts(items)
%RECORD_TEXTS A JSON list of strings: ITEMS is a cell of code-unit rows, and a
%   logical scalar in ITEMS stands for null (a missing string).
node.t = 'S';
node.v = items(:).';
end
