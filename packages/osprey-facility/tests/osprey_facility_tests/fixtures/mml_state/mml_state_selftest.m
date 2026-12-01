function failed = mml_state_selftest(out)
%MML_STATE_SELFTEST The three state recorders on synthetic inputs.
%
%   FAILED = MML_STATE_SELFTEST(OUT) runs the loaded-state, lattice and
%   data-file recorders of the record folder on synthetic inputs and writes
%   to the folder OUT:
%
%     state.json      MML_RECORD_STATE of a synthetic AO and AD, globals
%                     (THERING among them) and root application data,
%                     with texts that hold the secrets of mask.json in each
%                     form the mask covers;
%     chain/0000-state.json, 0001-state.json, 0002-state.json
%                     MML_RECORD_STATE's chain records of that state and
%                     of two changes of it (a global changed and a key
%                     added that the record cannot hold; AO changed and a
%                     global gone);
%     omitted.json    the whole record of the state with that key: the
%                     key left out and named;
%     lattice.json    MML_RECORD_LATTICE of a synthetic lattice;
%     datafile.json   MML_RECORD_DATAFILE of a synthetic MAT file that
%                     holds every recordable class (MML_STATE_VALUE_SET);
%     partial.json    MML_RECORD_DATAFILE of a synthetic MAT file that
%                     holds a variable of a class the record cannot hold
%                     between two it can: the record in part;
%     selftest.txt    the result of every check;
%     sources.sha256  the SHA-256 of each source file the fixture depends on.
%
%   It returns the number of failed checks and stops with an error when
%   there is one, so a batch run exits non-zero. It clears every global and
%   every root application-data key first, so run it in a fresh MATLAB.
%   test_mml_state_fixture.py holds the three records to the codec. To
%   refresh the fixture, run
%
%       addpath('<package>/src/osprey_facility/layers/mml/matlab/record')
%       addpath('<package>/tests/osprey_facility_tests/fixtures/mml_state')
%       mml_state_selftest('<output folder>')
%
%   and copy the files and the chain folder here.

here = fileparts(mfilename('fullpath'));
recordDir = fileparts(which('mml_record_dumps'));
if isempty(recordDir)
    error('mml_state_selftest:path', 'the record folder is not on the path');
end
addpath(fullfile(fileparts(here), 'mml_record'));
if ~exist(out, 'dir')
    mkdir(out);
end
mask = fullfile(here, 'mask.json');
A = 'Tr0ub4dor&3xyz';
B = 'c0rrect-h0rse-b4ttery';
results = {};

% ------------------------------------------------------------------ the loaded state
clearvars -global
existing = fieldnames(getappdata(0));
for i = 1:numel(existing)
    rmappdata(0, existing{i});
end
ring = synthetic_lattice();
AO = struct();
AO.BPM = struct('FamilyName', 'BPM', 'MemberOf', {{'BPM'; 'Diagnostics'}}, ...
    'DeviceList', [1, 1; 1, 2], 'ElementList', [1; 2], 'Status', [1; 0]);
AO.BPM.Monitor = struct('Mode', 'Simulator', 'DataType', 'Scalar', ...
    'ChannelNames', ['Ring:BPM1:X'; 'Ring:BPM2:X'], 'Units', 'Hardware', ...
    'HW2PhysicsParams', [1e-3; 1e-3], 'Handles', [NaN; NaN]);
AO.QF = struct('FamilyName', 'QF', 'DeviceList', [1, 1]);
AO.QF.Setpoint = struct('ChannelNames', 'Ring:QF1:SP', 'Range', [0, 200]);
AD = struct('Machine', 'Synthetic', 'SubMachine', 'Ring', ...
    'OperationalMode', 'Mode 2 - synthetic optics', 'Energy', 1.9, 'ATModel', 'synthetic_lattice');
AD.Directory = struct('DataRoot', '<copy>/data/', 'OpsData', '<copy>/data/ops/');
settings = struct();
settings.Url = 'https://operator:Tr0ub4dor%263xyz@host.example/x';
settings.Basic = ['Basic ', matlab.net.base64encode(uint8(['user:', B]))];
settings.Plain = ['pw=', A];
settings.UserSecret = ['operator:', B];
settings.Base64 = matlab.net.base64encode(uint8(A));
settings.Rows = ['clean row        '; 'pw ', A];
settings.List = {'clean', ['pw ', B]};
settings.Near = 'Tr0ub4dor';
settings.Clean = 'nothing here';
map = containers.Map('KeyType', 'char', 'ValueType', 'any');
map('host') = 'host.example';
map('password') = A;
charMap = containers.Map('KeyType', 'char', 'ValueType', 'char');
charMap('host') = 'host.example';
charMap('password') = A;
global THERING GLOBAL_COUNT GLOBAL_TOKEN %#ok<GVMIS>
THERING = ring;
GLOBAL_COUNT = int32(7);
GLOBAL_TOKEN = ["token " + B, "spare"];
setappdata(0, 'AcceleratorObjects', AO);
setappdata(0, 'AcceleratorData', AD);
setappdata(0, 'SyntheticSettings', settings);
setappdata(0, 'SyntheticMap', map);
setappdata(0, 'SyntheticCharMap', charMap);
globalsBefore = sort(who('global'));
keysBefore = sort(fieldnames(getappdata(0)));

file = fullfile(out, 'state.json');
session = mml_record_state(file, 'mode-2', mask);
r = mml_record_read(file);
check('the state record reads back as a 1x1 struct', isstruct(r) && isscalar(r));
check('the state record has its parts in order', isequal(fieldnames(r), ...
    {'session'; 'AO'; 'AD'; 'THERING'; 'globals'; 'appdata'}));
check('the session names the mode key', strcmp(r.session.mode, 'mode-2'));
check('the session names the operational mode', ...
    strcmp(r.session.OperationalMode, AD.OperationalMode));
check('the session date is UTC', ~isempty(regexp(r.session.date, ...
    '^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$', 'once')));
check('the session section is returned', isequal(session, r.session));
check('AO in full', isequaln(r.AO, AO));
check('AD in full', isequaln(r.AD, AD));
check('THERING in full', isequaln(r.THERING, ring));
check('every global', isequal(fieldnames(r.globals), {'GLOBAL_COUNT'; 'GLOBAL_TOKEN'; 'THERING'}) ...
    && isequal(r.globals.GLOBAL_COUNT, int32(7)) && isequaln(r.globals.THERING, ring));
check('every application-data key', isequal(fieldnames(r.appdata), ...
    {'AcceleratorData'; 'AcceleratorObjects'; 'SyntheticCharMap'; 'SyntheticMap'; ...
    'SyntheticSettings'}) ...
    && isequaln(r.appdata.AcceleratorObjects, AO));
s = r.appdata.SyntheticSettings;
check('mask plain', marker(s.Plain, 'site-a'));
check('mask URL-encoded', marker(s.Url, 'site-a'));
check('mask base64', marker(s.Base64, 'site-a'));
check('mask base64 of user:secret', marker(s.Basic, 'site-b'));
check('mask user:secret', marker(s.UserSecret, 'site-b'));
check('mask a char matrix whole', marker(s.Rows, 'site-a'));
check('mask a cell element', strcmp(s.List{1}, 'clean') && marker(s.List{2}, 'site-b'));
check('mask a string array whole', marker(r.globals.GLOBAL_TOKEN, 'site-b'));
m = r.appdata.SyntheticMap;
check('mask a map value', isa(m, 'containers.Map') && strcmp(m('host'), 'host.example') ...
    && marker(m('password'), 'site-a'));
check('mask a map that cannot hold the marker whole', marker(r.appdata.SyntheticCharMap, 'site-a'));
check('a near miss is kept', strcmp(s.Near, 'Tr0ub4dor'));
check('a clean value is kept', strcmp(s.Clean, 'nothing here'));
text = file_text(file);
check('no form of a secret is left in the record', ~contains(text, A) && ~contains(text, B) ...
    && ~contains(text, 'Tr0ub4dor%26') && ~contains(text, settings.Base64(1:16)) ...
    && ~contains(text, settings.Basic(7:end)));
live = getappdata(0, 'SyntheticSettings');
liveMap = getappdata(0, 'SyntheticMap');
check('the live state is unchanged', strcmp(live.Plain, ['pw=', A]) ...
    && strcmp(liveMap('password'), A) && GLOBAL_TOKEN(1) == "token " + B);
check('the recorder adds no global', isequal(sort(who('global')), globalsBefore));
check('the recorder adds no application data', isequal(sort(fieldnames(getappdata(0))), keysBefore));

% ------------------------------------------------------------------ the chain
% 0000: the state above, each part once. 0001: one global changed, a key added
% that holds a value the record cannot hold. 0002: AO changed (in both places),
% a global gone.
chainDir = fullfile(out, 'chain');
if ~exist(chainDir, 'dir')
    mkdir(chainDir);
end
f0 = fullfile(chainDir, '0000-state.json');
[~, p0] = mml_record_state(f0, 'mode-2', mask, []);
c0 = jsondecode(file_text(f0));
check('the chain record writes a part once', strcmp(c0.record, 'osprey-mml-state/2') ...
    && ~isfield(c0, 'base') && isfield(c0.parts.AO, 'class') ...
    && isequal(c0.parts.appdata.AcceleratorObjects, struct('x_same', 'AO')) ...
    && isequal(c0.parts.globals.THERING, struct('x_same', 'THERING')));
check('the prints name every part', isequal({p0.name}, {'AO', 'AD', 'THERING', ...
    'globals.GLOBAL_COUNT', 'globals.GLOBAL_TOKEN', 'globals.THERING', ...
    'appdata.AcceleratorData', 'appdata.AcceleratorObjects', 'appdata.SyntheticCharMap', ...
    'appdata.SyntheticMap', 'appdata.SyntheticSettings'}) ...
    && all(cellfun(@(b) isa(b, 'uint8') && ~isempty(b), {p0.bytes})));
GLOBAL_COUNT = int32(8);
setappdata(0, 'SyntheticTable', struct('t', table(1)));
f1 = fullfile(chainDir, '0001-state.json');
[~, p1] = mml_record_state(f1, 'mode-2', mask, struct('file', '0000-state.json', 'prints', p0));
c1 = jsondecode(file_text(f1));
check('an unchanged part is written as the base', strcmp(c1.base, '0000-state.json') ...
    && isequal(c1.parts.AO, struct('x_base', true)) ...
    && isequal(c1.parts.appdata.AcceleratorObjects, struct('x_base', true)) ...
    && isequal(c1.parts.appdata.SyntheticSettings, struct('x_base', true)));
check('a changed part is written in full', isfield(c1.parts.globals.GLOBAL_COUNT, 'class'));
check('a part the record cannot hold is left out and named, and the record goes on', ...
    ~isfield(c1.parts.appdata, 'SyntheticTable') && isfield(c1, 'omitted') ...
    && ~isempty(strfind(file_text(f1), '.appdata.SyntheticTable.t')) ...
    && ~isempty(strfind(file_text(f1), '"table"')) ...
    && ~isempty(p1(strcmp({p1.name}, 'appdata.SyntheticTable')).omission));
whole = fullfile(out, 'omitted.json');
mml_record_state(whole, 'mode-2', mask);
w = mml_record_read(whole);
check('the whole record names a left-out part in omitted', ...
    isequal(fieldnames(w), {'session'; 'AO'; 'AD'; 'THERING'; 'globals'; 'appdata'; 'omitted'}) ...
    && ~isfield(w.appdata, 'SyntheticTable') && strcmp(w.omitted.part, 'appdata.SyntheticTable') ...
    && strcmp(w.omitted.class, 'table') && strcmp(w.omitted.path, '.appdata.SyntheticTable.t') ...
    && strcmp(w.omitted.identifier, 'mml_record:class'));
AO.QF.Setpoint.Range = [0, 300];
setappdata(0, 'AcceleratorObjects', AO);
clear global GLOBAL_COUNT
f2 = fullfile(chainDir, '0002-state.json');
mml_record_state(f2, 'mode-2', mask, struct('file', '0001-state.json', 'prints', p1));
c2 = jsondecode(file_text(f2));
check('a part changed in two places is written once', isfield(c2.parts.AO, 'class') ...
    && isequal(c2.parts.appdata.AcceleratorObjects, struct('x_same', 'AO')) ...
    && isequal(c2.parts.THERING, struct('x_base', true)));
check('a part that is gone has no part', ~isfield(c2.parts.globals, 'GLOBAL_COUNT'));
check('a left-out part stays named in a delta', isfield(c2, 'omitted') ...
    && ~isfield(c2.parts.appdata, 'SyntheticTable'));
rmappdata(0, 'SyntheticTable');

refused = fullfile(out, 'refused.json');
try
    mml_record_state(refused, 'mode-2', fullfile(out, 'no-such-table.json'));
    check('a missing mask table is refused', false, 'written');
catch err
    check('a missing mask table is refused', strcmp(err.identifier, 'mml_record:mask') ...
        && ~exist(refused, 'file'), err.message);
end
try
    mml_record_lattice(refused, 'mode-2', mask, struct(settings.Base64(1:16), 1));
    check('a form the mask cannot replace is refused', false, 'written');
catch err
    check('a form the mask cannot replace is refused', ...
        strcmp(err.identifier, 'mml_record:credential') && contains(err.message, 'site-a') ...
        && ~exist(refused, 'file'), err.message);
end
clearvars -global
for key = fieldnames(getappdata(0)).'
    rmappdata(0, key{1});
end

% ------------------------------------------------------------------ the lattice
file = fullfile(out, 'lattice.json');
session = mml_record_lattice(file, 'mode-2', mask, ring);
r = mml_record_read(file);
check('the lattice record has its parts in order', isequal(fieldnames(r), {'session'; 'lattice'}));
check('the lattice session names the mode key', strcmp(r.session.mode, 'mode-2') ...
    && isequal(fieldnames(r.session), {'mode'; 'date'}) && isequal(session, r.session));
check('the lattice in full', isequaln(r.lattice, ring));
check('the lattice keeps the element order', iscell(r.lattice) ...
    && isequal(cellfun(@(e) e.FamName, r.lattice, 'UniformOutput', false), {'D1'; 'QF'; 'B1'}));

% ------------------------------------------------------------------ the data file
[names, members] = mml_state_value_set();
v = cell2struct(members(:), names(:), 1);
mat = fullfile(out, 'synthetic.mat');
save(mat, '-struct', 'v', '-v7');
file = fullfile(out, 'datafile.json');
mml_record_datafile(file, mat, mask);
r = mml_record_read(file);
check('the data file record has its parts in order', isequal(fieldnames(r), {'format'; 'variables'}));
check('the data file format -v7', strcmp(r.format, '-v7'));
check('the variables in file order', isequal(fieldnames(r.variables), names(:)));
for i = 1:numel(names)
    name = names{i};
    if ~isfield(r.variables, name)
        check(['value ', name], false, 'missing');
        continue
    end
    e = r.variables.(name);
    a = v.(name);
    check(['attributes ', name], isequal(fieldnames(e), ...
        {'class'; 'size'; 'global'; 'sparse'; 'complex'; 'value'}) && strcmp(e.class, class(a)) ...
        && ~e.global && e.sparse == issparse(a) ...
        && e.complex == ((isnumeric(a) || islogical(a)) && ~isreal(a)));
    b = e.value;
    switch name
        case 'anonymous'
            fa = functions(a);
            fb = functions(b);
            ok = strcmp(func2str(a), func2str(b)) && isequaln(fa.workspace{1}, fb.workspace{1});
        case {'map_char', 'map_double', 'map_empty'}
            ok = strcmp(a.KeyType, b.KeyType) && strcmp(a.ValueType, b.ValueType) ...
                && isequaln(keys(a), keys(b)) && isequaln(values(a), values(b));
        otherwise
            ok = isequaln(a, b) && strcmp(class(a), class(b)) && isequal(size(a), size(b));
    end
    check(['value ', name], ok);
end
formats = {'-v6', '-v7.3'};
for i = 1:numel(formats)
    x = 1; %#ok<NASGU>
    other = fullfile(out, ['format', strrep(formats{i}, '.', '_'), '.mat']);
    save(other, 'x', formats{i});
    probe = fullfile(out, 'format.json');
    mml_record_datafile(probe, other, mask);
    p = mml_record_read(probe);
    check(['the data file format ', formats{i}], strcmp(p.format, formats{i}));
    delete(probe);
end
t = table(1); %#ok<NASGU>
bad = fullfile(out, 'unrecordable.mat');
save(bad, 't');
try
    mml_record_datafile(refused, bad, mask);
    check('an unrecordable variable is refused with its class and path', false, 'written');
catch err
    check('an unrecordable variable is refused with its class and path', ...
        strcmp(err.identifier, 'mml_record:class') && contains(err.message, 'table') ...
        && contains(err.message, '.variables.t.value') && ~exist(refused, 'file'), err.message);
end

x = 1; %#ok<NASGU>
y = 'kept'; %#ok<NASGU>
mixed = fullfile(out, 'mixed.mat');
save(mixed, 'x', 't', 'y', '-v7');
file = fullfile(out, 'partial.json');
mml_record_datafile(file, mixed, mask);
r = mml_record_read(file);
check('a file that mixes recordable and unrecordable variables is recorded in part', ...
    isequal(fieldnames(r), {'format'; 'variables'; 'omitted'}) ...
    && isequal(fieldnames(r.variables), {'x'; 'y'}) && isequal(r.variables.x.value, 1) ...
    && strcmp(r.variables.y.value, 'kept'));
check('a left-out variable is named with its class and cause', ...
    isequal(fieldnames(r.omitted), {'t'}) && isequal(fieldnames(r.omitted.t), {'class'; 'cause'}) ...
    && strcmp(r.omitted.t.class, 'table') && contains(r.omitted.t.cause, 'table') ...
    && contains(r.omitted.t.cause, '.variables.t.value'));
delete(mixed);

write_sources(fullfile(out, 'sources.sha256'), here, recordDir);
failed = sum(~cellfun(@(c) c{1}, results));
fid = fopen(fullfile(out, 'selftest.txt'), 'w');
fprintf(fid, '# The state recorders self-test. Written by mml_state_selftest.m; do not edit.\n');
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
    error('mml_state_selftest:failed', '%d of %d checks failed (see selftest.txt)', ...
        failed, numel(results));
end

    function check(what, ok, detail)
        if nargin < 3
            detail = '';
        end
        results{end + 1} = {logical(ok), what, detail};
    end
end

function ring = synthetic_lattice()
% Three AT elements, a column cell as AT keeps it.
d = struct('FamName', 'D1', 'Length', 1.5, 'PassMethod', 'DriftPass');
q = struct('FamName', 'QF', 'Length', 0.25, 'K', 1.25, 'PolynomA', [0, 0], ...
    'PolynomB', [0, 1.25], 'MaxOrder', 1, 'NumIntSteps', 10, ...
    'PassMethod', 'StrMPoleSymplectic4Pass');
b = struct('FamName', 'B1', 'Length', 1, 'BendingAngle', pi / 16, ...
    'EntranceAngle', pi / 32, 'ExitAngle', pi / 32, 'PolynomA', [0, 0, 0], ...
    'PolynomB', [0, 0, 0], 'MaxOrder', 2, 'NumIntSteps', 10, ...
    'PassMethod', 'BndMPoleSymplectic4Pass');
ring = {d; q; b};
end

function yes = marker(x, site)
yes = isa(x, 'mml_record_credential') && strcmp(x.Site, site);
end

function text = file_text(file)
fid = fopen(file, 'r');
text = char(fread(fid, inf, '*uint8').');
fclose(fid);
end

function write_sources(path, here, recordDir)
% The SHA-256 of every source file the fixture depends on, by its path in the package.
record = 'src/osprey_facility/layers/mml/matlab/record';
fixtures = 'tests/osprey_facility_tests/fixtures';
files = {};
for name = {'mml_record_credential.m', 'mml_record_dumps.m', 'mml_record_loads.m', ...
        'mml_record_read.m', 'mml_record_write.m', 'mml_record_state.m', ...
        'mml_record_lattice.m', 'mml_record_datafile.m', 'mml_record_refusal.m'}
    files(end + 1, :) = {fullfile(recordDir, name{1}), [record, '/', name{1}]}; %#ok<AGROW>
end
helpers = [dir(fullfile(recordDir, 'private', 'record_*.m')); ...
    dir(fullfile(recordDir, 'private', 'state_*.m'))];
for n = 1:numel(helpers)
    files(end + 1, :) = {fullfile(recordDir, 'private', helpers(n).name), ...
        [record, '/private/', helpers(n).name]}; %#ok<AGROW>
end
for name = {'mml_state_selftest.m', 'mml_state_value_set.m', 'mask.json'}
    files(end + 1, :) = {fullfile(here, name{1}), [fixtures, '/mml_state/', name{1}]}; %#ok<AGROW>
end
files(end + 1, :) = {fullfile(fileparts(here), 'mml_record', '@AccObj', 'AccObj.m'), ...
    [fixtures, '/mml_record/@AccObj/AccObj.m']};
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
