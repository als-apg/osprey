function failed = mml_generated_writes_selftest(out)
%MML_GENERATED_WRITES_SELFTEST The install step of a configuration with write files.
%
%   FAILED = MML_GENERATED_WRITES_SELFTEST(OUT) checks the install files a
%   configuration with write files has besides the four of every
%   configuration (folder generated/writes/), as an export ships them: one
%   folder install/ with the install step of generated/writes/, the install
%   step of generated/ under the name MML_GENERATED_INSTALL_BASE, the
%   write-file step and the load statement.
%
%   - MML_GENERATED_INSTALL_BASE: the step of generated/ runs by its file
%     name (its function line names MML_GENERATED_INSTALL);
%   - MML_GENERATED_INSTALL: a fixture output (files/, tables/ and writes/)
%     is installed into a target with one call; it returns a path per
%     record, data files, stage files, write files; a write file holds its
%     sites; a second install is refused;
%   - MML_GENERATED_WRITES: a stem that is a stage file and a write file is
%     refused, as is a write file that is no 1x1 struct, and a name that is
%     no stem; with no folder writes/ nothing is written;
%   - MMLGEN_LOAD: it runs the loader of the folder MMLGEN_CONFIG names,
%     leaves the folder off the path, appends its call marker to the
%     site-read log, and refuses a folder with no loader.
%
%   It writes OUT/selftest.txt and OUT/sources.sha256, the fixture
%   test_mml_generated_writes_fixture.py holds. To refresh, in a fresh
%   MATLAB:
%
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/record')
%       addpath('<package>/tests/osprey_facility_tests/fixtures/mml_generated_writes')
%       mml_generated_writes_selftest('<output folder>')
%
%   and copy the two files here. The folder generated/ must not be on the
%   path: the self-test puts its own copy of install/ there.

here = fileparts(mfilename('fullpath'));
recordDir = fileparts(which('mml_record_read'));
if isempty(recordDir)
    error('mml_generated_writes_selftest:path', 'the record folder is not on the path');
end
if ~isempty(which('mml_generated_install'))
    error('mml_generated_writes_selftest:path', 'an install step is on the path already');
end
generatedDir = fullfile(fileparts(recordDir), 'generated');
writesDir = fullfile(generatedDir, 'writes');
if ~exist(out, 'dir')
    mkdir(out);
end
work = tempname;
mkdir(work);
cleaner = onCleanup(@() rmdir(work, 's'));
results = {};

% --- install/, as an export with write files ships it ----------------------
install = fullfile(work, 'install');
mkdir(install);
for name = {'mml_generated_path.m', 'mml_write_datafile.m', 'mmlgen_value.m'}
    copyfile(fullfile(generatedDir, name{1}), install);
end
copyfile(fullfile(generatedDir, 'mml_generated_install.m'), ...
    fullfile(install, 'mml_generated_install_base.m'));
for name = {'mml_generated_install.m', 'mml_generated_writes.m', 'mmlgen_load.m'}
    copyfile(fullfile(writesDir, name{1}), install);
end
addpath(install);
offpath = onCleanup(@() rmpath(install));

% --- a fixture output ------------------------------------------------------
mask = fullfile(work, 'mask.json');
fid = fopen(mask, 'w'); fprintf(fid, '{}'); fclose(fid);
original = fullfile(work, 'orig', 'data.mat');
mkdir(fileparts(original));
kept = 1.5; %#ok<NASGU>
save(original, 'kept', '-v7');
output = fullfile(work, 'output');
mkdir(fullfile(output, 'files', 'a'));
mkdir(fullfile(output, 'tables'));
mkdir(fullfile(output, 'writes'));
mml_record_datafile(fullfile(output, 'files', 'a', 'data.mat.json'), original, mask);
table = struct('gain', 2.5, 'table', magic(3));
mml_record_write(fullfile(output, 'tables', 'fixture.json'), table);
setup = struct('s4c9', 'c:PB:X', 's4c2', 0.25, 's2c5', [1 2 3]);
mml_record_write(fullfile(output, 'writes', 'setup.json'), setup);
packed = struct('s1c1', 7);
mml_record_write(fullfile(work, 'packed.json'), packed);
gzip(fullfile(work, 'packed.json'), fullfile(output, 'writes'));

% --- the step of the other parts, under its second name --------------------
base = fullfile(work, 'base');
try
    listed = mml_generated_install_base(output, base);
    check('the step of the other parts runs under its second name', isequal(listed, ...
        {'a/data.mat'; 'mmlgen/mmlgen_fixture.mat'}), strjoin(listed', ','));
catch err
    check('the step of the other parts runs under its second name', false, err.message);
end

% --- the install step ------------------------------------------------------
target = fullfile(work, 'config', 'out');
try
    listed = mml_generated_install(output, target);
    check('install writes every data, stage and write file', isequal(listed, ...
        {'a/data.mat'; 'mmlgen/mmlgen_fixture.mat'; 'mmlgen/mmlgen_packed.mat'; ...
        'mmlgen/mmlgen_setup.mat'}), strjoin(listed', ','));
catch err
    check('install writes every data, stage and write file', false, err.message);
end
check('every returned path is a file', all(cellfun(@(p) exist(fullfile(target, p), 'file') == 2, ...
    {'a/data.mat', 'mmlgen/mmlgen_fixture.mat', 'mmlgen/mmlgen_packed.mat', 'mmlgen/mmlgen_setup.mat'})));
check('a stage file holds the table', ...
    isequal(load(fullfile(target, 'mmlgen', 'mmlgen_fixture.mat')), table));
check('a write file holds its sites in the record''s order', ...
    isequal(load(fullfile(target, 'mmlgen', 'mmlgen_setup.mat')), setup) && ...
    isequal(fieldnames(load(fullfile(target, 'mmlgen', 'mmlgen_setup.mat'))), fieldnames(setup)));
check('a packed write file is installed', ...
    isequal(load(fullfile(target, 'mmlgen', 'mmlgen_packed.mat')), packed));
refused('install refuses to overwrite a file', @() mml_generated_install(output, target), ...
    'mml_generated:install');

% --- the write-file step ---------------------------------------------------
alone = fullfile(work, 'alone');
listed = mml_generated_writes(output, alone);
check('the write-file step alone writes the write files, sorted', isequal(listed, ...
    {'mmlgen/mmlgen_packed.mat'; 'mmlgen/mmlgen_setup.mat'}), strjoin(listed', ','));
refused('a stem of a stage file and a write file is refused', ...
    @() mml_generated_writes(output, fullfile(work, 'twice'), {'mmlgen/mmlgen_setup.mat'}), ...
    'mml_generated:install');
check('a refused stem writes no file', ~exist(fullfile(work, 'twice', 'mmlgen', 'mmlgen_setup.mat'), 'file'));
both = fullfile(work, 'both');
mkdir(fullfile(both, 'tables'));
mkdir(fullfile(both, 'writes'));
mml_record_write(fullfile(both, 'tables', 'setup.json'), table);
mml_record_write(fullfile(both, 'writes', 'setup.json'), setup);
refused('install refuses a stem under tables/ and writes/', ...
    @() mml_generated_install(both, fullfile(work, 'bothout')), 'mml_generated:install');
bad = fullfile(work, 'bad');
mkdir(fullfile(bad, 'writes'));
mml_record_write(fullfile(bad, 'writes', 'setup.json'), [1 2 3]);
refused('a write file that is no 1x1 struct is refused', ...
    @() mml_generated_writes(bad, fullfile(work, 'badout')), 'mml_generated:install');
odd = fullfile(work, 'odd');
mkdir(fullfile(odd, 'writes'));
mml_record_write(fullfile(odd, 'writes', 'no-stem.json'), setup);
refused('a name that is no stem is refused', ...
    @() mml_generated_writes(odd, fullfile(work, 'oddout')), 'mml_generated:install');
none = fullfile(work, 'none');
mkdir(none);
check('with no folder writes/ nothing is written', ...
    isempty(mml_generated_writes(none, fullfile(work, 'noneout'))) && ...
    ~exist(fullfile(work, 'noneout'), 'dir'));

% --- the load statement ----------------------------------------------------
config = fullfile(work, 'loader');
mkdir(config);
fid = fopen(fullfile(config, 'mml_generated_load.m'), 'w');
fprintf(fid, 'function mml_generated_load(folder)\n');
fprintf(fid, 'setappdata(0, ''mmlgen_writes_selftest'', folder);\nend\n');
fclose(fid);
sitelog = fullfile(work, 'site.log');
setenv('MMLGEN_CONFIG', config);
setenv('MMLGEN_SITE_LOG', sitelog);
before = path;
try
    mmlgen_load();
    check('the load statement runs the loader of the named folder', ...
        isequal(getappdata(0, 'mmlgen_writes_selftest'), config));
catch err
    check('the load statement runs the loader of the named folder', false, err.message);
end
check('the load statement leaves the folder off the path', strcmp(path, before));
lines = strsplit(strtrim(fileread(sitelog)), newline);
check('the load statement appends its call marker to the site-read log', ...
    numel(lines) == 1 && ~isempty(regexp(lines{1}, ...
    '^#config,mml_generated_writes_selftest:\d+$', 'once')), strjoin(lines, '|'));
setenv('MMLGEN_CONFIG', none);
refused('a folder with no loader is refused', @() mmlgen_load(), 'mmlgen:config');
setenv('MMLGEN_CONFIG', '');
refused('no named folder is refused', @() mmlgen_load(), 'mmlgen:config');
setenv('MMLGEN_SITE_LOG', '');
if isappdata(0, 'mmlgen_writes_selftest')
    rmappdata(0, 'mmlgen_writes_selftest');
end

write_sources(fullfile(out, 'sources.sha256'), here, generatedDir);
failed = sum(~cellfun(@(c) c{1}, results));
fid = fopen(fullfile(out, 'selftest.txt'), 'w');
fprintf(fid, '# The write-file install self-test. Written by mml_generated_writes_selftest.m; do not edit.\n');
fprintf(fid, 'matlab: %s\n', version);
for i = 1:numel(results)
    if results{i}{1}
        fprintf(fid, 'pass %s\n', results{i}{2});
    else
        fprintf(fid, 'FAIL %s: %s\n', results{i}{2}, results{i}{3});
    end
end
fprintf(fid, 'checks: %d\nfailed: %d\n', numel(results), failed);
fclose(fid);
if failed > 0
    error('mml_generated_writes_selftest:failed', '%d of %d checks failed (see selftest.txt)', ...
        failed, numel(results));
end

    function check(what, ok, detail)
        if nargin < 3
            detail = '';
        end
        results{end + 1} = {logical(ok), what, detail};
    end

    function refused(what, call, identifier)
        try
            call();
            check(what, false, 'no error');
        catch caught
            check(what, strcmp(caught.identifier, identifier), caught.identifier);
        end
    end
end

function write_sources(path, here, generatedDir)
% The SHA-256 of every source file the fixture depends on, by its path in the package.
generated = 'src/osprey_facility/layers/mml/matlab/generated';
fixture = 'tests/osprey_facility_tests/fixtures/mml_generated_writes';
files = {};
for name = {'mml_generated_install.m', 'mml_generated_path.m', 'mml_write_datafile.m', 'mmlgen_value.m'}
    files(end + 1, :) = {fullfile(generatedDir, name{1}), [generated, '/', name{1}]}; %#ok<AGROW>
end
for name = {'mml_generated_install.m', 'mml_generated_writes.m', 'mmlgen_load.m'}
    files(end + 1, :) = {fullfile(generatedDir, 'writes', name{1}), [generated, '/writes/', name{1}]}; %#ok<AGROW>
end
files(end + 1, :) = {fullfile(here, 'mml_generated_writes_selftest.m'), ...
    [fixture, '/mml_generated_writes_selftest.m']};
[~, order] = sort(files(:, 2));
files = files(order, :);
fid = fopen(path, 'w');
for n = 1:size(files, 1)
    fprintf(fid, '%s  %s\n', sha256(files{n, 1}), files{n, 2});
end
fclose(fid);
end

function hex = sha256(file)
fid = fopen(file, 'r');
bytes = fread(fid, inf, '*uint8');
fclose(fid);
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(bytes, 'int8'));
digest = typecast(md.digest(), 'uint8');
hex = lower(reshape(dec2hex(digest, 2).', 1, []));
end
