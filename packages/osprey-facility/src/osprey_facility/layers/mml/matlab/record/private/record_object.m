function node = record_object(keys, values)
%RECORD_OBJECT A JSON object node of the writer: KEYS (cellstr) and VALUES (nodes).
%   The emitter sorts the keys; the order given here does not matter.
node.t = 'o';
node.k = keys;
node.v = values;
end
