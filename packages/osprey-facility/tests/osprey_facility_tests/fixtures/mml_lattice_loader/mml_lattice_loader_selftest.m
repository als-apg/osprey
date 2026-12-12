function failed = mml_lattice_loader_selftest(out)
%MML_LATTICE_LOADER_SELFTEST The lattice-only loader, run by a reload of the model.
%
%   FAILED = MML_LATTICE_LOADER_SELFTEST(OUT) checks the lattice-only loader
%   (generated/lattice/mmlgen_lattice.m) as a configuration ships it, with
%   the lattice loader of a generated configuration (config/ beside this
%   file: mml_generated_lattice.m and THERING.json, as the generator writes
%   them; test_mml_lattice_loader_fixture.py holds them to the generator).
%
%   The AD names the loader as its lattice function (AD.ATModel), and the
%   model is reloaded the way the Middle Layer reloads it (loadat: read the
%   AD, evaluate AD.ATModel). The reload sets THERING from the
%   configuration and leaves the AO, every family's mode with it, and the AD
%   as they were. The folder of the configuration also holds a full loader
%   (mml_generated_load.m) that would install an AO of other modes: it is
%   not called. The loader leaves the folder off the path and refuses a
%   folder with no lattice loader.
%
%   It writes OUT/selftest.txt and OUT/sources.sha256, the fixture
%   test_mml_lattice_loader_fixture.py holds. To refresh, in a fresh
%   MATLAB:
%
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/record')
%       addpath('<package>/tests/osprey_facility_tests/fixtures/mml_lattice_loader')
%       mml_lattice_loader_selftest('<output folder>')
%
%   and copy the two files here. The folder generated/ must not be on the
%   path: the self-test puts its own copy of install/ there.

here = fileparts(mfilename('fullpath'));
recordDir = fileparts(which('mml_record_read'));
if isempty(recordDir)
    error('mml_lattice_loader_selftest:path', 'the record folder is not on the path');
end
if ~isempty(which('mmlgen_lattice'))
    error('mml_lattice_loader_selftest:path', 'a lattice-only loader is on the path already');
end
generatedDir = fullfile(fileparts(recordDir), 'generated');
if ~exist(out, 'dir')
    mkdir(out);
end
work = tempname;
mkdir(work);
results = {};

% --- install/, as a configuration whose AD names the loader ships it ---------
install = fullfile(work, 'install');
mkdir(install);
copyfile(fullfile(generatedDir, 'lattice', 'mmlgen_lattice.m'), install);
config = fullfile(work, 'config');
mkdir(config);
copyfile(fullfile(here, 'config', 'mml_generated_lattice.m'), config);
copyfile(fullfile(here, 'config', 'THERING.json'), config);
% The full loader of the folder: were it called, every family would be Simulator.
fid = fopen(fullfile(config, 'mml_generated_load.m'), 'w');
fprintf(fid, 'function mml_generated_load(folder)\n');
fprintf(fid, 'setappdata(0, ''AcceleratorObjects'', struct(''PICK'', struct(''Monitor'', struct(''Mode'', ''Simulator''))));\nend\n');
fclose(fid);
addpath(install);
saved = {getappdata(0, 'AcceleratorObjects'), getappdata(0, 'AcceleratorData')};
global THERING
savedRing = THERING;
cleaner = onCleanup(@() restore(work, install, saved, savedRing));

% --- the Middle Layer's state before the reload ---------------------------
AO.PICK.FamilyName = 'PICK';
AO.PICK.Monitor.Mode = 'Online';
AO.PICK.Setpoint.Mode = 'Online';
AO.KICK.FamilyName = 'KICK';
AO.KICK.Monitor.Mode = 'Online';
AO.KICK.Setpoint.Mode = 'Special';
AD.ATModel = 'mmlgen_lattice';
AD.Energy = 1.5;
setappdata(0, 'AcceleratorObjects', AO);
setappdata(0, 'AcceleratorData', AD);
THERING = {};
setenv('MMLGEN_CONFIG', config);
before = path;

% --- the reload ----------------------------------------------------------
try
    reload_model();
    check('the reload sets THERING from the configuration', ...
        isequal(THERING, mml_record_read(fullfile(config, 'THERING.json'))) && ~isempty(THERING));
catch err
    check('the reload sets THERING from the configuration', false, err.message);
end
after = getappdata(0, 'AcceleratorObjects');
check('the reload leaves every family''s mode as it was', ...
    isequal(after, AO) && strcmp(after.PICK.Monitor.Mode, 'Online') ...
    && strcmp(after.KICK.Setpoint.Mode, 'Special'));
check('the reload leaves the AD as it was', isequal(getappdata(0, 'AcceleratorData'), AD));
check('the loader leaves the folder off the path', strcmp(path, before));

% --- refusals --------------------------------------------------------------
none = fullfile(work, 'none');
mkdir(none);
setenv('MMLGEN_CONFIG', none);
refused('a folder with no lattice loader is refused', @() mmlgen_lattice(), 'mmlgen:config');
setenv('MMLGEN_CONFIG', '');
refused('no named folder is refused', @() mmlgen_lattice(), 'mmlgen:config');

write_sources(fullfile(out, 'sources.sha256'), here, generatedDir);
failed = sum(~cellfun(@(c) c{1}, results));
fid = fopen(fullfile(out, 'selftest.txt'), 'w');
fprintf(fid, '# The lattice-only loader self-test. Written by mml_lattice_loader_selftest.m; do not edit.\n');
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
    error('mml_lattice_loader_selftest:failed', '%d of %d checks failed (see selftest.txt)', ...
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

function reload_model()
% The Middle Layer's reload of the model (simulators/at/loadat.m): it reads the AD
% and evaluates the lattice function the AD names.
AD = getappdata(0, 'AcceleratorData');
eval(AD.ATModel)
end

function restore(work, install, saved, savedRing)
global THERING
THERING = savedRing;
names = {'AcceleratorObjects', 'AcceleratorData'};
for n = 1:2
    if isempty(saved{n})
        if isappdata(0, names{n})
            rmappdata(0, names{n});
        end
    else
        setappdata(0, names{n}, saved{n});
    end
end
setenv('MMLGEN_CONFIG', '');
rmpath(install);
rmdir(work, 's');
end

function write_sources(path, here, generatedDir)
% The SHA-256 of every source file the fixture depends on, by its path in the package.
generated = 'src/osprey_facility/layers/mml/matlab/generated';
fixture = 'tests/osprey_facility_tests/fixtures/mml_lattice_loader';
files = {fullfile(generatedDir, 'lattice', 'mmlgen_lattice.m'), [generated, '/lattice/mmlgen_lattice.m']};
for name = {'mml_generated_lattice.m', 'THERING.json'}
    files(end + 1, :) = {fullfile(here, 'config', name{1}), [fixture, '/config/', name{1}]}; %#ok<AGROW>
end
files(end + 1, :) = {fullfile(here, 'mml_lattice_loader_selftest.m'), ...
    [fixture, '/mml_lattice_loader_selftest.m']};
[~, order] = sort(files(:, 2));
files = files(order, :);
fid = fopen(path, 'w');
for n = 1:size(files, 1)
    fprintf(fid, '%s  %s\n', sha256(files{n, 1}), files{n, 2});
end
fclose(fid);
end

function digest = sha256(path)
fid = fopen(path, 'r');
data = fread(fid, inf, '*uint8');
fclose(fid);
engine = java.security.MessageDigest.getInstance('SHA-256');
engine.update(data);
bytes = typecast(engine.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2)', 1, []));
end
