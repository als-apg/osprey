function node = record_text(text)
%RECORD_TEXT A JSON string node of the writer: TEXT as a row of UTF-16 code units.
node.t = 's';
node.v = double(text(:).');
end
