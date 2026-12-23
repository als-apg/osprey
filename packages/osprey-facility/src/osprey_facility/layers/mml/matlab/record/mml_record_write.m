function mml_record_write(path, value)
%MML_RECORD_WRITE Write the typed record of a value to a file.
%
%   MML_RECORD_WRITE(PATH, VALUE) writes MML_RECORD_DUMPS(VALUE) to PATH,
%   byte for byte. The record is made in full before the file is opened, so
%   a value of a class outside the record's list (error mml_record:class)
%   leaves no file behind.
%
%   To record several named values, write them as the fields of one 1x1
%   struct, in the order they are recorded.
%
%   See also MML_RECORD_DUMPS, MML_RECORD_READ.

text = mml_record_dumps(value);
[fid, message] = fopen(path, 'w');
if fid < 0
    error('mml_record:io', 'cannot write the record %s: %s', path, message);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, uint8(text), 'uint8');
end
