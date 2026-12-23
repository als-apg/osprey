function value = mml_record_read(path)
%MML_RECORD_READ The value the typed record in a file holds.
%
%   VALUE = MML_RECORD_READ(PATH) is MML_RECORD_LOADS of the file's bytes.
%
%   See also MML_RECORD_LOADS, MML_RECORD_WRITE.

[fid, message] = fopen(path, 'r');
if fid < 0
    error('mml_record:io', 'cannot read the record %s: %s', path, message);
end
bytes = fread(fid, inf, '*uint8').';
fclose(fid);
value = mml_record_loads(bytes);
end
