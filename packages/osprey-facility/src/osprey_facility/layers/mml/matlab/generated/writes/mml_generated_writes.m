function written = mml_generated_writes(output, target, taken)
%MML_GENERATED_WRITES Write the generated write files.
%
%   WRITTEN = MML_GENERATED_WRITES(OUTPUT, TARGET) writes, from the
%   configuration folder OUTPUT, into the folder TARGET, each write file:
%   OUTPUT/writes/<stem>.json (or .json.gz) holds the typed record of a 1x1
%   struct, one field per read site of a write call; it is saved (-v7) as
%   TARGET/mmlgen/mmlgen_<stem>.mat, the file MMLGEN_VALUE(<stem>, <site>)
%   reads. It has the form of a stage file and is saved the same way.
%
%   WRITTEN = MML_GENERATED_WRITES(OUTPUT, TARGET, TAKEN) refuses a write
%   file whose path is in the cell array TAKEN, the paths written before
%   (relative to TARGET). A stem names one file: the same stem as a stage
%   file and as a write file is refused.
%
%   WRITTEN is a cell column of the written paths relative to TARGET,
%   sorted. A stem that is no file name is refused, as is an existing file
%   at a path to write. With no folder OUTPUT/writes nothing is written.
%
%   The typed-record reader (MML_RECORD_READ) must be on the path, or in
%   the folder record/ beside this file.
%
%   See also MML_GENERATED_INSTALL, MMLGEN_VALUE, MML_GENERATED_PATH.

if nargin < 3
    taken = {};
end
output = char(output);
target = char(target);
here = fileparts(mfilename('fullpath'));
if isempty(which('mml_record_read')) && exist(fullfile(here, 'record'), 'dir')
    addpath(fullfile(here, 'record'));
end
written = {};
root = fullfile(output, 'writes');
if ~exist(root, 'dir')
    return
end
for stem = stems(root)
    name = ['mmlgen/mmlgen_' stem{1} '.mat'];
    if any(strcmp(taken, name))
        error('mml_generated:install', 'two files of the stem %s', stem{1});
    end
    value = read_any(source(root, stem{1}));
    if ~isstruct(value) || ~isscalar(value)
        error('mml_generated:install', 'the write file %s is not a 1x1 struct', stem{1});
    end
    dest = fullfile(target, 'mmlgen', ['mmlgen_' stem{1} '.mat']);
    if exist(dest, 'file')
        error('mml_generated:install', 'the file %s exists already', dest);
    end
    if ~exist(fileparts(dest), 'dir')
        mkdir(fileparts(dest));
    end
    save(dest, '-struct', 'value', '-v7');
    written{end + 1, 1} = name; %#ok<AGROW>
end
end

function found = stems(root)
% The stems of the records ROOT/<stem>.json and ROOT/<stem>.json.gz, sorted.
found = {};
listed = dir(root);
for i = 1:numel(listed)
    name = listed(i).name;
    if listed(i).isdir
        if ~any(strcmp(name, {'.', '..'}))
            error('mml_generated:install', 'a write-file record is writes/<stem>.json: %s/', name);
        end
        continue
    end
    if endsWith(name, '.json.gz')
        stem = name(1:end - 8);
    elseif endsWith(name, '.json')
        stem = name(1:end - 5);
    else
        continue
    end
    if ~isvarname(['mmlgen_' stem])
        error('mml_generated:install', 'a write-file record is writes/<stem>.json: %s', stem);
    end
    if any(strcmp(found, stem))
        error('mml_generated:install', 'two records of %s', stem);
    end
    found{end + 1} = stem; %#ok<AGROW>
end
found = sort(found);
end

function path = source(root, stem)
path = fullfile(root, [stem '.json']);
if ~exist(path, 'file')
    path = [path '.gz'];
end
end

function value = read_any(path)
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
