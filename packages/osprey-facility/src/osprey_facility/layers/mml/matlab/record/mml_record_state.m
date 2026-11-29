function session = mml_record_state(out, mode, maskTable)
%MML_RECORD_STATE Record the loaded state of the Middle Layer after a start-up.
%
%   SESSION = MML_RECORD_STATE(OUT, MODE, MASKTABLE) writes the typed record
%   of the state a start-up left in this MATLAB to the file OUT. The record
%   is one 1x1 struct with these fields, in this order:
%
%     session   the session section: MODE (the mode key the caller loaded),
%               OperationalMode (AD.OperationalMode as loaded, [] when AD
%               has no such field) and date (the recording date, UTC,
%               yyyy-MM-ddTHH:mm:ssZ);
%     AO        getappdata(0, 'AcceleratorObjects'), in full;
%     AD        getappdata(0, 'AcceleratorData'), in full;
%     THERING   the global THERING, in full;
%     globals   every global variable (who global), one field each, by
%               name in sorted order;
%     appdata   every application-data key of the root object, one field
%               each, by key in sorted order.
%
%   A value that is not set is recorded as [] (an empty double). Each part
%   is recorded in full, so AO, AD and THERING also appear under globals or
%   appdata. Every input is an argument: OUT the output file, MODE the mode
%   key (a char row), MASKTABLE the path of the mask table (a JSON object
%   site id -> secret, as credential_scan.py --emit-mask writes it).
%
%   Before writing, every text that holds a secret of the mask table, plain,
%   base64 (also of user:secret, at any offset), URL-encoded or as
%   user:secret, is replaced by MML_RECORD_CREDENTIAL(site); see
%   MML_RECORD_DATAFILE for the rule. The recorder reads the state and
%   never changes it, and keeps no state of its own in a global or the
%   root object's application data. It returns the session section.
%
%   Errors: mml_record:class (a value of a class the record cannot hold,
%   with its class and path; no file is written), mml_record:mask (the mask
%   table), mml_record:credential (a credential form the mask cannot
%   replace), mml_record:io.
%
%   See also MML_RECORD_LATTICE, MML_RECORD_DATAFILE, MML_RECORD_WRITE.

if ~ischar(mode) || size(mode, 1) ~= 1
    error('mml_record:argument', 'the mode key must be a char row');
end
table = state_mask_table(maskTable);

AO = getappdata(0, 'AcceleratorObjects');
AD = getappdata(0, 'AcceleratorData');
operational = [];
if isstruct(AD) && isscalar(AD) && isfield(AD, 'OperationalMode')
    operational = AD.OperationalMode;
end
session = struct('mode', mode, 'OperationalMode', [], 'date', state_date());
session.OperationalMode = operational;

names = sort(who('global'));
globals = struct();
for i = 1:numel(names)
    globals.(names{i}) = global_value(names{i});
end
ring = [];
if any(strcmp(names, 'THERING'))
    ring = globals.THERING;
end

data = getappdata(0);
keys = sort(fieldnames(data));
appdata = struct();
for i = 1:numel(keys)
    appdata.(keys{i}) = data.(keys{i});
end

state = struct('session', [], 'AO', [], 'AD', [], 'THERING', [], 'globals', [], 'appdata', []);
state.session = session;
state.AO = AO;
state.AD = AD;
state.THERING = ring;
state.globals = globals;
state.appdata = appdata;
state_finish(out, state, table);
end

function value = global_value(name__)
% The value of the global NAME__, read without declaring it in the caller.
eval(['global ', name__]);
value = eval(name__);
end
