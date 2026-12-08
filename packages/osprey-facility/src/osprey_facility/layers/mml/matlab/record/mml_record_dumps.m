function text = mml_record_dumps(value)
%MML_RECORD_DUMPS The typed record of a value, as its canonical bytes.
%
%   TEXT = MML_RECORD_DUMPS(VALUE) returns the record of VALUE as a char row:
%   the JSON document {"record": "osprey-mml-record/1", "value": <entry>}
%   in the canonical form, ending with one newline. Every character of TEXT
%   is ASCII, so TEXT is also the file's bytes.
%
%   The format is the one osprey_facility.layers.mml.record states in its
%   module text, and TEXT is byte for byte what that module's dumps writes
%   for the same value. In short:
%
%   - every entry states its class and its size (no trailing 1 after the
%     second place); elements are listed in column-major order;
%   - a numeric, integer or logical element is its bits as lowercase hex,
%     big-endian, full width, so -0, every NaN payload and both infinities
%     are kept; a complex array adds "imag", also when every imaginary part
%     is zero; a sparse array lists its stored elements with "rows" and
%     "cols" in the order find returns them;
%   - a char lists its rows, padding included, pages in column-major order;
%     a string lists its elements, null for a missing one;
%   - a function handle is its func2str text starting with "@" (an anonymous
%     function adds "workspace", the struct of the values it captured, when
%     it captured any); a function name is a char, never a handle;
%   - a struct lists its fields in order and each element's values; a cell
%     lists its elements; a containers.Map lists its key and value types and
%     its keys and values in the order keys() returns; a datetime states its
%     format, its time zone and per element the whole POSIX seconds and the
%     fraction (NaT is NaN in both); an old-style object is its class name
%     and struct(obj);
%   - an mml_record_credential is the credential marker {"$credential": site},
%     the only entry without class and size.
%
%   Any other class stops the writer with error mml_record:class, naming the
%   class and the value path ("<root>" for the value itself, then ".field",
%   "(2).field", "{3}" and so on). The writer never writes a value in some
%   other form.
%
%   Canonical form: keys sorted by code point, one space of indent per
%   level, each list item and each key on its own line, "," at the end of a
%   line between items, ": " after a key, [] and {} for an empty list or
%   object, pure-ASCII strings ("\uXXXX" with lowercase digits for every code
%   unit outside 0x20-0x7E apart from the short escapes \b \f \n \r \t, \"
%   and \\), and numbers only as non-negative decimal integers.
%
%   See also MML_RECORD_WRITE, MML_RECORD_LOADS, MML_RECORD_READ,
%   MML_RECORD_CREDENTIAL.

doc = record_object({'record', 'value'}, ...
    {record_text('osprey-mml-record/1'), record_entry(value, '')});
text = record_emit(doc);
end
