function failed = mml_generated_selftest(out)
%MML_GENERATED_SELFTEST Round trip of the stage writer and the read helper.
%
%   FAILED = MML_GENERATED_SELFTEST(OUT) checks the four files of the
%   generated configuration's install step (folder generated/):
%
%   - MML_WRITE_DATAFILE: for each case (every MAT format, every class the
%     record holds, globals, sparse, complex, an old-style object, an ASCII
%     matrix needing 17 digits), an original is saved, recorded with
%     MML_RECORD_DATAFILE, written from that record, recorded again, and
%     the two records must be byte-equal; a partial record writes only the
%     variables it holds;
%   - MML_GENERATED_INSTALL: a fixture output (files/ and tables/) is
%     installed into a target; each file lands at its copy path and each
%     stage file at mmlgen/;
%   - MML_GENERATED_PATH and MMLGEN_VALUE: a copy of install/ beside the
%     written mmlgen/ is put on the path; a fixture function (and its local
%     function) and a fixture script read in both forms; the site-read log
%     holds one load and every read; CLEAR FUNCTIONS makes one more load,
%     recorded.
%
%   It writes OUT/selftest.txt and OUT/sources.sha256, the fixture
%   test_mml_generated_fixture.py holds. To refresh, in a fresh MATLAB:
%
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/record')
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/generated')
%       addpath('<package>/tests/osprey_facility_tests/fixtures/mml_generated')
%       mml_generated_selftest('<output folder>')
%
%   and copy the two files here.

here = fileparts(mfilename('fullpath'));
generatedDir = fileparts(which('mml_write_datafile'));
recordDir = fileparts(which('mml_record_datafile'));
if isempty(generatedDir) || isempty(recordDir)
    error('mml_generated_selftest:path', 'the record and generated folders are not on the path');
end
addpath(fullfile(fileparts(here), 'mml_record'));   % the old-style class @AccObj
if ~exist(out, 'dir')
    mkdir(out);
end
work = tempname;
mkdir(work);
cleaner = onCleanup(@() rmdir(work, 's'));
mask = fullfile(work, 'mask.json');
fid = fopen(mask, 'w'); fprintf(fid, '{}'); fclose(fid);
results = {};

% --- the data-file writer -------------------------------------------------
cases = datafile_cases();
for i = 1:size(cases, 1)
    name = cases{i, 1};
    original = fullfile(work, 'orig', cases{i, 2});
    mkdir(fileparts(original));
    cases{i, 3}(original);
    first = fullfile(work, [name '.first.json']);
    second = fullfile(work, [name '.second.json']);
    written = fullfile(work, 'written', cases{i, 2});
    try
        mml_record_datafile(first, original, mask);
        mml_write_datafile(written, first);
        mml_record_datafile(second, written, mask);
        check(['round trip ' name], strcmp(file_text(first), file_text(second)));
    catch err
        check(['round trip ' name], false, err.message);
    end
end

partial = struct('format', '-v7', 'variables', struct(), 'omitted', struct());
partial.variables.kept = struct('class', 'double', 'size', [1 1], 'global', false, ...
    'sparse', false, 'complex', false, 'value', 7);
partial.omitted.fig = struct('class', 'matlab.ui.Figure', 'cause', 'not held');
pfile = fullfile(work, 'partial.mat');
mml_write_datafile(pfile, partial);
w = whos('-file', pfile);
check('a partial record writes only the variables it holds', isequal({w.name}, {'kept'}));

try
    mml_write_datafile(fullfile(work, 'bad.mat'), struct('variables', struct()));
    check('a value that is not a data-file record is refused', false);
catch err
    check('a value that is not a data-file record is refused', strcmp(err.identifier, 'mml_write:record'));
end

% --- the install step -----------------------------------------------------
output = fullfile(work, 'output');
mkdir(fullfile(output, 'files', 'a', 'b'));
mkdir(fullfile(output, 'tables'));
mml_record_datafile(fullfile(output, 'files', 'a', 'b', 'data.mat.json'), ...
    fullfile(work, 'orig', cases{1, 2}), mask);
mml_record_datafile(fullfile(work, 'ramp.json'), fullfile(work, 'orig', 'ramp.txt'), mask);
gzip(fullfile(work, 'ramp.json'), fullfile(output, 'files', 'a'));
movefile(fullfile(output, 'files', 'a', 'ramp.json.gz'), fullfile(output, 'files', 'a', 'ramp.txt.json.gz'));
table = struct('gain', 2.5, 'offset', -1, 'table', magic(3));
mml_record_write(fullfile(output, 'tables', 'fixture.json'), table);
target = fullfile(work, 'config', 'out');
listed = mml_generated_install(output, target);
check('install writes every data file and stage file, sorted', isequal(listed, ...
    {'a/b/data.mat'; 'a/ramp.txt'; 'mmlgen/mmlgen_fixture.mat'}), strjoin(listed', ','));
check('an installed MAT file is the recorded one', ...
    strcmp(file_text(fullfile(output, 'files', 'a', 'b', 'data.mat.json')), ...
    rerecord(fullfile(target, 'a', 'b', 'data.mat'), work, mask)));
check('an installed ASCII file is the recorded one', ...
    strcmp(file_text(fullfile(work, 'ramp.json')), rerecord(fullfile(target, 'a', 'ramp.txt'), work, mask)));
check('a stage file holds the table', isequal(load(fullfile(target, 'mmlgen', 'mmlgen_fixture.mat')), table));
try
    mml_generated_install(output, target);
    check('install refuses to overwrite a file', false);
catch err
    check('install refuses to overwrite a file', strcmp(err.identifier, 'mml_generated:install'));
end

% --- the path step and the read helper -------------------------------------
install = fullfile(target, 'install');
mkdir(install);
for name = {'mml_write_datafile.m', 'mmlgen_value.m', 'mml_generated_install.m', 'mml_generated_path.m'}
    copyfile(fullfile(generatedDir, name{1}), install);
end
saved = path;
restore = onCleanup(@() path(saved));
rmpath(generatedDir);
log = fullfile(work, 'site-read.log');
setenv('MMLGEN_SITE_LOG', log);
clear functions %#ok<CLFUNC>
addpath(install);
mml_generated_path();
check('the path step puts install/ first', strcmp(fileparts(which('mmlgen_value')), install));
check('the path step puts mmlgen/ on the path', ~isempty(which('mmlgen_fixture.mat')));
v = mmlgen_fixture_function();
check('a function and its local function read in both forms', v == 1.5);
[sg, st] = run_fixture_script();
check('a script reads in both forms', sg == 2.5 && isequal(st, magic(3)));
clear functions %#ok<CLFUNC>
mmlgen_value('fixture', 'gain');
lines = strsplit(strtrim(file_text(log)), newline);
check('the site-read log is complete', isequal(lines, {'#load,fixture', 'fixture,gain', ...
    'fixture,offset', 'fixture,gain', 'fixture,table', '#load,fixture', 'fixture,gain'}), strjoin(lines, ';'));
try
    mmlgen_value('fixture', 'nosite');
    check('an unknown site is refused', false);
catch err
    check('an unknown site is refused', strcmp(err.identifier, 'mmlgen:site'));
end
try
    mmlgen_value('nostem', 'gain');
    check('an unknown stem is refused', false);
catch err
    check('an unknown stem is refused', strcmp(err.identifier, 'mmlgen:file'));
end
setenv('MMLGEN_SITE_LOG', '');

write_sources(fullfile(out, 'sources.sha256'), here, generatedDir);
failed = sum(~cellfun(@(c) c{1}, results));
fid = fopen(fullfile(out, 'selftest.txt'), 'w');
fprintf(fid, '# The stage-writer self-test. Written by mml_generated_selftest.m; do not edit.\n');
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
    error('mml_generated_selftest:failed', '%d of %d checks failed (see selftest.txt)', ...
        failed, numel(results));
end

    function check(what, ok, detail)
        if nargin < 3
            detail = '';
        end
        results{end + 1} = {logical(ok), what, detail};
    end
end

function [g, t] = run_fixture_script()
% The script runs in a workspace of its own (the self-test's is static: it has a nested function).
mmlgen_fixture_script;
g = fixture_script_gain;
t = fixture_script_table;
end

function cases = datafile_cases()
% name, file name, writer of the original.
cases = {
    'v7_classes', 'v7.mat', @(f) save_vars(f, '-v7')
    'v6_classes', 'v6.mat', @(f) save_vars(f, '-v6')
    'v73_classes', 'v73.mat', @(f) save_vars(f, '-v7.3')
    'v4_matrix', 'v4.mat', @(f) save_v4(f)
    'global', 'global.mat', @(f) save_global(f)
    'old_object', 'object.mat', @(f) save_object(f)
    'ascii', 'ramp.txt', @(f) save_ascii(f)
    };
end

function save_vars(file, format)
d = [pi -0 NaN Inf; 1e-310 2 3 4]; %#ok<NASGU>
s1 = single([1.5 -2]); %#ok<NASGU>
i8 = int8([-128 127]); u16 = uint16(65535); i64 = int64(-9007199254740993); u64 = intmax('uint64'); %#ok<NASGU>
b = [true false]; %#ok<NASGU>
c = ['ab '; 'cd ']; %#ok<NASGU>
sp = sparse([1 0; 0 2.5]); %#ok<NASGU>
z = [1+2i, -0-3i]; %#ok<NASGU>
st = struct('name', {'q1', 'q2'}, 'k', {1.2, []}); %#ok<NASGU>
ce = {1, 'two', {3}}; %#ok<NASGU>
e = zeros(0, 3); %#ok<NASGU>
save(file, 'd', 's1', 'i8', 'u16', 'i64', 'u64', 'b', 'c', 'sp', 'z', 'st', 'ce', 'e', format);
end

function save_v4(file)
m = [1 2; 3 4.25]; %#ok<NASGU>
t = 'text'; %#ok<NASGU>
save(file, 'm', 't', '-v4');
end

function save_global(file)
global MML_GENERATED_SELFTEST_G
MML_GENERATED_SELFTEST_G = [1 2 3];
plain = 4; %#ok<NASGU>
save(file, 'MML_GENERATED_SELFTEST_G', 'plain');
clear global MML_GENERATED_SELFTEST_G
end

function save_object(file)
o = AccObj('QF', [1 2]); %#ok<NASGU>
save(file, 'o');
end

function save_ascii(file)
v = [0.1 1/3 -2e-17; 6.02214076e23 1 0];
fid = fopen(file, 'w');
fprintf(fid, '%.17g %.17g %.17g\n', v.');
fclose(fid);
end

function text = rerecord(file, work, mask)
again = [tempname(work) '.json'];
mml_record_datafile(again, file, mask);
text = file_text(again);
end

function text = file_text(file)
fid = fopen(file, 'r');
text = char(fread(fid, inf, '*uint8').');
fclose(fid);
end

function write_sources(path, here, generatedDir)
% The SHA-256 of every source file the fixture depends on, by its path in the package.
generated = 'src/osprey_facility/layers/mml/matlab/generated';
fixture = 'tests/osprey_facility_tests/fixtures/mml_generated';
files = {};
for name = {'mml_generated_install.m', 'mml_generated_path.m', 'mml_write_datafile.m', 'mmlgen_value.m'}
    files(end + 1, :) = {fullfile(generatedDir, name{1}), [generated, '/', name{1}]}; %#ok<AGROW>
end
for name = {'mml_generated_selftest.m', 'mmlgen_fixture_function.m', 'mmlgen_fixture_script.m'}
    files(end + 1, :) = {fullfile(here, name{1}), [fixture, '/', name{1}]}; %#ok<AGROW>
end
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
