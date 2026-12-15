function node = record_list(items)
%RECORD_LIST A JSON list node of the writer: ITEMS is a cell of nodes.
node.t = 'a';
node.v = items(:).';
end
