function mml_write_datafile(file, record)
%MML_WRITE_DATAFILE Write a data file from its typed record.
%
%   MML_WRITE_DATAFILE(FILE, RECORD) writes the data file FILE that the
%   typed record RECORD states. RECORD is the value MML_RECORD_DATAFILE
%   records (a 1x1 struct with the fields format and variables, and
%   omitted when the record holds the file in part), or the path of a file
%   that holds that record (plain, or gzip-compressed with the extension
%   .gz).
%
%   format 'ascii' writes the one variable as an ASCII matrix that load
%   reads: one line per row, each element as %.17g, so every double reads
%   back with the same bits. Any other format ('-v4', '-v6', '-v7',
%   '-v7.3') writes a MAT file of that format with the variables in record
%   order, each of the class and value recorded, a global variable saved as
%   a global. A variable the record names under omitted is not written:
%   the record does not hold its value.
%
%   Recording the written file again with MML_RECORD_DATAFILE gives the
%   record back: class, size, attributes and every bit of each value. The
%   bytes of a MAT file are not the original's (its header date differs).
%
%   Errors: mml_write:record when RECORD is not a data-file record;
%   mml_write:io when FILE cannot be written.
%
%   See also MML_RECORD_DATAFILE, MML_GENERATED_INSTALL.

if ischar(record) || isstring(record)
    record = read_record(char(record));
end
if ~isstruct(record) || ~isscalar(record) || ~isfield(record, 'format') || ...
        ~isfield(record, 'variables') || ~isstruct(record.variables)
    error('mml_write:record', 'not a data-file record (format, variables): %s', file);
end
folder = fileparts(file);
if ~isempty(folder) && ~exist(folder, 'dir')
    [ok, message] = mkdir(folder);
    if ~ok
        error('mml_write:io', 'cannot make the folder %s: %s', folder, message);
    end
end
format = char(record.format);
names = fieldnames(record.variables);
if strcmp(format, 'ascii')
    if numel(names) ~= 1
        error('mml_write:record', 'an ASCII record holds one variable, not %d: %s', numel(names), file);
    end
    write_ascii(file, record.variables.(names{1}).value);
    return
end
if ~any(strcmp(format, {'-v4', '-v6', '-v7', '-v7.3'}))
    error('mml_write:record', 'unknown data-file format %s: %s', format, file);
end
write_mat(file, format, record.variables);
end

function write_ascii(file, v)
% One line per row, %.17g per element, space-separated.
if ~isa(v, 'double') || issparse(v) || ~isreal(v) || ndims(v) > 2
    error('mml_write:record', 'an ASCII matrix is a real full 2-D double: %s', file);
end
[fid, message] = fopen(file, 'w');
if fid < 0
    error('mml_write:io', 'cannot write %s: %s', file, message);
end
closer = onCleanup(@() fclose(fid));
for r = 1:size(v, 1)
    fprintf(fid, '%s\n', strjoin(arrayfun(@(x) sprintf('%.17g', x), v(r, :), ...
        'UniformOutput', false), ' '));
end
end

function write_mat(mml_write_file_, mml_write_format_, mml_write_vars_)
% Each variable is made in this workspace under its own name (a global one
% declared global first) and saved alone: the first one in the record's
% format, each further one appended. One save of all the names would write
% them in the order of this workspace (by name, for variables made by eval),
% not in record order; an appended variable goes to the end of the file. The
% locals carry a prefix no Middle Layer variable has.
mml_write_names_ = fieldnames(mml_write_vars_);
for mml_write_i_ = 1:numel(mml_write_names_)
    mml_write_n_ = mml_write_names_{mml_write_i_};
    if strncmp(mml_write_n_, 'mml_write_', 10)
        error('mml_write:record', 'variable name %s is reserved', mml_write_n_);
    end
    mml_write_a_ = mml_write_vars_.(mml_write_n_);
    if isfield(mml_write_a_, 'global') && mml_write_a_.global
        eval(['global ' mml_write_n_]);
    end
    eval([mml_write_n_ ' = mml_write_a_.value;']);
    try
        if mml_write_i_ == 1
            save(mml_write_file_, mml_write_n_, mml_write_format_);
        else
            save(mml_write_file_, mml_write_n_, '-append');
        end
    catch mml_write_err_
        error('mml_write:io', 'cannot write %s: %s', mml_write_file_, mml_write_err_.message);
    end
    clear(mml_write_n_);
end
end

function value = read_record(path)
% The record in PATH; a .gz file is decompressed into a temporary folder first.
if endsWith(path, '.gz')
    scratch = tempname;
    mkdir(scratch);
    cleaner = onCleanup(@() rmdir(scratch, 's'));
    unpacked = gunzip(path, scratch);
    value = mml_record_read(unpacked{1});
else
    value = mml_record_read(path);
end
end
