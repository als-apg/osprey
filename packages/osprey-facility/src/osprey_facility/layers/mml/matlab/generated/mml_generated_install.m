function written = mml_generated_install(output, target)
%MML_GENERATED_INSTALL Write the generated data files and stage files.
%
%   WRITTEN = MML_GENERATED_INSTALL(OUTPUT, TARGET) writes, from the
%   configuration folder OUTPUT, into the folder TARGET:
%
%     - each data file: OUTPUT/files/<copy path>.json (or .json.gz) holds
%       the typed record of the data file at <copy path>; it is written by
%       MML_WRITE_DATAFILE to TARGET/<copy path>;
%     - each stage file: OUTPUT/tables/<stem>.json (or .json.gz) holds the
%       typed record of a 1x1 struct, one field per read site; it is saved
%       (-v7) as TARGET/mmlgen/mmlgen_<stem>.mat.
%
%   WRITTEN is a cell column of the written paths relative to TARGET, in
%   the order written (data files, then stage files, each sorted). A
%   relative path that leaves TARGET is refused, as is an existing file at
%   a path to write.
%
%   The typed-record reader (MML_RECORD_READ) must be on the path, or in
%   the folder record/ beside this file.
%
%   See also MML_WRITE_DATAFILE, MMLGEN_VALUE, MML_GENERATED_PATH.

output = char(output);
target = char(target);
here = fileparts(mfilename('fullpath'));
if isempty(which('mml_record_read')) && exist(fullfile(here, 'record'), 'dir')
    addpath(fullfile(here, 'record'));
end
if ~exist(target, 'dir')
    mkdir(target);
end
written = {};
for rel = records(fullfile(output, 'files'))
    dest = destination(target, rel{1});
    mml_write_datafile(dest, fullfile(output, 'files', [rel{1} suffix(output, 'files', rel{1})]));
    written{end + 1, 1} = rel{1}; %#ok<AGROW>
end
for rel = records(fullfile(output, 'tables'))
    stem = rel{1};
    if contains(stem, '/') || ~isvarname(['mmlgen_' stem])
        error('mml_generated:install', 'a stage-file record is tables/<stem>.json: %s', stem);
    end
    value = read_any(fullfile(output, 'tables', [stem suffix(output, 'tables', stem)]));
    if ~isstruct(value) || ~isscalar(value)
        error('mml_generated:install', 'the stage file %s is not a 1x1 struct', stem);
    end
    name = ['mmlgen/mmlgen_' stem '.mat'];
    dest = destination(target, name);
    save(dest, '-struct', 'value', '-v7');
    written{end + 1, 1} = name; %#ok<AGROW>
end
end

function rels = records(root)
% The record paths under ROOT, relative and without .json/.json.gz, sorted.
rels = {};
if ~exist(root, 'dir')
    return
end
found = dir(fullfile(root, '**', '*.json*'));
for i = 1:numel(found)
    if found(i).isdir
        continue
    end
    full = fullfile(found(i).folder, found(i).name);
    rel = strrep(full(numel(root) + 2:end), filesep, '/');
    if endsWith(rel, '.json.gz')
        rel = rel(1:end - 8);
    elseif endsWith(rel, '.json')
        rel = rel(1:end - 5);
    else
        continue
    end
    if any(strcmp(rels, rel))
        error('mml_generated:install', 'two records of %s', rel);
    end
    rels{end + 1} = rel; %#ok<AGROW>
end
rels = sort(rels);
end

function s = suffix(output, kind, rel)
if exist(fullfile(output, kind, [rel '.json']), 'file')
    s = '.json';
else
    s = '.json.gz';
end
end

function dest = destination(target, rel)
parts = strsplit(rel, '/');
if any(strcmp(parts, '..')) || any(strcmp(parts, '')) || startsWith(rel, '/')
    error('mml_generated:install', 'the path %s leaves the target', rel);
end
dest = fullfile(target, parts{:});
if exist(dest, 'file')
    error('mml_generated:install', 'the file %s exists already', dest);
end
folder = fileparts(dest);
if ~exist(folder, 'dir')
    mkdir(folder);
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
