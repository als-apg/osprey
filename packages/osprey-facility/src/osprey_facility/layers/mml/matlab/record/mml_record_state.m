function [session, prints] = mml_record_state(out, mode, maskTable, base)
%MML_RECORD_STATE Record the loaded state of the Middle Layer after a start-up or a call.
%
%   SESSION = MML_RECORD_STATE(OUT, MODE, MASKTABLE) writes the whole state
%   record of the state left in this MATLAB to the file OUT. The record is
%   one 1x1 struct with these fields, in this order:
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
%               each, by key in sorted order;
%     omitted   only when a part is left out (below).
%
%   A value that is not set is recorded as [] (an empty double). Each part
%   is recorded in full, so AO, AD and THERING also appear under globals or
%   appdata.
%
%   [SESSION, PRINTS] = MML_RECORD_STATE(OUT, MODE, MASKTABLE, BASE) writes
%   the chain state record (osprey-mml-state/2) instead: the same parts,
%   each written once. A part whose value is that of the same part of the
%   base is written {"$base": true}; a part whose value is that of an
%   earlier part of this record is written {"$same": "<part>"} (AO and
%   appdata.AcceleratorObjects, THERING and globals.THERING). BASE is [] for
%   a record with no base, else a 1x1 struct with file (the base record's
%   file name, in the folder of OUT) and prints (the PRINTS that record
%   returned). PRINTS, returned by both forms, holds per part its name, the
%   bytes MATLAB serialises its value to (getByteStreamFromArray; equal
%   bytes, equal value) and its omission; pass it on as the next record's
%   base. A recorder that records after every call writes one chain:
%
%       [~, p] = mml_record_state('0000-state.json', mode, mask, []);
%       [~, p] = mml_record_state('0001-state.json', mode, mask, ...
%           struct('file', '0000-state.json', 'prints', p));
%
%   The module osprey_facility.layers.mml.state states both forms and reads
%   them (read_state rebuilds the whole record of a chain record).
%
%   The parts are session, AO, AD, THERING, globals.<name> and
%   appdata.<key>. A part the record cannot hold is left out and the
%   record goes on: a value of a class the record cannot hold
%   (mml_record:class) or a part whose text still holds a form of a secret
%   after masking (mml_record:credential, as a secret in a field name or a
%   map key). The record then names each left-out part in omitted, a 1-by-N
%   struct with the char rows part, class (the class refused), path (where
%   the writer met it, .appdata.<key>...) and identifier (the error); a
%   secret in them is replaced in place by '<credential:SITE>'. Only the
%   session cannot be left out.
%
%   Every input is an argument: OUT the output file, MODE the mode key (a
%   char row), MASKTABLE the path of the mask table (a JSON object site id
%   -> secret, as credential_scan.py --emit-mask writes it). Before writing,
%   every text that holds a secret of the mask table, plain, base64 (also of
%   user:secret, at any offset), URL-encoded or as user:secret, is replaced
%   by MML_RECORD_CREDENTIAL(site); see MML_RECORD_DATAFILE for the rule.
%   The recorder reads the state and never changes it, and keeps no state of
%   its own in a global or the root object's application data. It returns
%   the session section.
%
%   Errors: mml_record:argument, mml_record:mask (the mask table),
%   mml_record:credential (a form of a secret in the session section or in
%   a part name), mml_record:io. No file is written on an error.
%
%   See also MML_RECORD_LATTICE, MML_RECORD_DATAFILE, MML_RECORD_WRITE,
%   MML_RECORD_REFUSAL.

if ~ischar(mode) || size(mode, 1) ~= 1
    error('mml_record:argument', 'the mode key must be a char row');
end
chain = nargin >= 4;
if chain && ~isempty(base)
    check_base(base);
else
    base = [];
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

% The parts, in record order: AO, AD, THERING, the globals, the keys.
globalNames = sort(who('global'));
data = getappdata(0);
keys = sort(fieldnames(data));
n = 3 + numel(globalNames) + numel(keys);
names = cell(1, n);
values = cell(1, n);
names(1:3) = {'AO', 'AD', 'THERING'};
values{1} = AO;
values{2} = AD;
for i = 1:numel(globalNames)
    names{3 + i} = ['globals.', globalNames{i}];
    values{3 + i} = global_value(globalNames{i});
    if strcmp(globalNames{i}, 'THERING')
        values{3} = values{3 + i};
    end
end
for i = 1:numel(keys)
    names{3 + numel(globalNames) + i} = ['appdata.', keys{i}];
    values{3 + numel(globalNames) + i} = data.(keys{i});
end

% Each part is 'base' (as in the base), 'same' (as the earlier part TWINS(i)),
% 'entry' (written) or 'omitted'. Only an 'entry' is masked and encoded.
prints = struct('name', names, 'bytes', cell(1, n), 'omission', cell(1, n));
kinds = cell(1, n);
twins = zeros(1, n);
nodes = cell(1, n);
baseNames = {};
if ~isempty(base)
    baseNames = {base.prints.name};
end
for i = 1:n
    bytes = part_bytes(values{i});
    prints(i).bytes = bytes;
    kind = '';
    if ~isempty(base) && ~isempty(bytes)
        j = find(strcmp(baseNames, names{i}), 1);
        if ~isempty(j) && isequal(base.prints(j).bytes, bytes)
            if isempty(base.prints(j).omission)
                kind = 'base';
            else
                kind = 'omitted';
                prints(i).omission = base.prints(j).omission;
            end
        end
    end
    if isempty(kind) && ~isempty(bytes)
        for q = 1:i - 1
            if any(strcmp(kinds{q}, {'entry', 'base'})) && isequal(prints(q).bytes, bytes)
                kind = 'same';
                twins(i) = q;
                break
            end
        end
    end
    if isempty(kind)
        [nodes{i}, omission] = part_entry(values{i}, names{i}, table);
        if isempty(omission)
            kind = 'entry';
        else
            kind = 'omitted';
            prints(i).omission = omission;
        end
    end
    kinds{i} = kind;
end
sessionNode = record_entry(state_mask(session, table), '.session');

% The check for a form of a secret the mask cannot reach: each written part
% that holds one is left out (and each part written as the same as it), and
% the record is made again.
text = emit(chain, base, sessionNode, names, kinds, twins, nodes, prints);
site = state_site(text, table);
if ~isempty(site)
    if ~isempty(state_site(record_emit(sessionNode), table))
        error('mml_record:credential', ['a form of the secret of site %s is left in ', ...
            'the session section after masking'], site);
    end
    for i = 1:n
        if strcmp(kinds{i}, 'entry') && (~isempty(state_site(names{i}, table)) ...
                || ~isempty(state_site(record_emit(nodes{i}), table)))
            kinds{i} = 'omitted';
            nodes{i} = [];
            prints(i).omission = held_secret(names{i}, values{i}, table);
        end
    end
    for i = 1:n
        if strcmp(kinds{i}, 'same') && strcmp(kinds{twins(i)}, 'omitted')
            kinds{i} = 'omitted';
            prints(i).omission = held_secret(names{i}, values{i}, table);
        end
    end
    text = emit(chain, base, sessionNode, names, kinds, twins, nodes, prints);
    site = state_site(text, table);
    if ~isempty(site)
        error('mml_record:credential', ['a form of the secret of site %s is left in ', ...
            'the record after masking (a name the mask cannot reach)'], site);
    end
end
[fid, message] = fopen(out, 'w');
if fid < 0
    error('mml_record:io', 'cannot write the record %s: %s', out, message);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, uint8(text), 'uint8');
end

function check_base(base)
ok = isstruct(base) && isscalar(base) && isfield(base, 'file') && isfield(base, 'prints') ...
    && ischar(base.file) && size(base.file, 1) == 1 && ~isempty(base.file) ...
    && ~any(base.file == '/' | base.file == '\') && ~any(strcmp(base.file, {'.', '..'})) ...
    && isstruct(base.prints) && all(isfield(base.prints, {'name', 'bytes', 'omission'}));
if ~ok
    error('mml_record:argument', ['the base is [] or a struct with file (a file name in ', ...
        'the folder of the record) and prints (as a state record returned them)']);
end
end

function value = global_value(name__)
% The value of the global NAME__, read without declaring it in the caller.
eval(['global ', name__]);
value = eval(name__);
end

function bytes = part_bytes(value)
% MATLAB's own serialisation of VALUE, or [] when it has none (the part is then
% always encoded).
quiet = warning('off', 'all');
restore = onCleanup(@() warning(quiet));
try
    bytes = getByteStreamFromArray(value);
catch
    bytes = [];
end
end

function [node, omission] = part_entry(value, name, table)
% The writer node of part NAME, or its omission when the record cannot hold it.
node = [];
omission = [];
try
    node = record_entry(state_mask(value, table), ['.', name]);
catch err
    if ~strcmp(err.identifier, 'mml_record:class')
        rethrow(err);
    end
    refusal = mml_record_refusal(err);
    if isempty(refusal.class) || isempty(refusal.path)
        refusal.class = class(value);
        refusal.path = ['.', name];
    end
    omission = struct('part', state_redact(name, table), ...
        'class', state_redact(refusal.class, table), ...
        'path', state_redact(refusal.path, table), 'identifier', err.identifier);
end
end

function omission = held_secret(name, value, table)
% The omission of part NAME, whose text holds a form of a secret.
omission = struct('part', state_redact(name, table), 'class', class(value), ...
    'path', state_redact(['.', name], table), 'identifier', 'mml_record:credential');
end

function text = emit(chain, base, sessionNode, names, kinds, twins, nodes, prints)
% The record's text, whole or chain.
top = {'AO', 'AD', 'THERING'};
partKeys = {'session'};
partNodes = {sessionNode};
groups = struct('globals', struct('k', {{}}, 'v', {{}}), 'appdata', struct('k', {{}}, 'v', {{}}));
for i = 1:numel(names)
    if strcmp(kinds{i}, 'omitted')
        continue
    end
    if chain
        node = chain_node(names, kinds, twins, nodes, i);
    elseif strcmp(kinds{i}, 'same')
        node = nodes{twins(i)};
    else
        node = nodes{i};
    end
    if i <= 3
        partKeys{end + 1} = top{i}; %#ok<AGROW>
        partNodes{end + 1} = node; %#ok<AGROW>
    else
        dot = find(names{i} == '.', 1);
        group = names{i}(1:dot - 1);
        groups.(group).k{end + 1} = names{i}(dot + 1:end);
        groups.(group).v{end + 1} = node;
    end
end
omitted = struct('part', {}, 'class', {}, 'path', {}, 'identifier', {});
for i = 1:numel(names)
    if strcmp(kinds{i}, 'omitted')
        omitted(end + 1) = prints(i).omission; %#ok<AGROW>
    end
end
partKeys = [partKeys, {'globals', 'appdata'}];
if chain
    partNodes = [partNodes, {record_object(groups.globals.k, groups.globals.v), ...
        record_object(groups.appdata.k, groups.appdata.v)}];
    docKeys = {'record', 'parts'};
    docNodes = {record_text('osprey-mml-state/2'), record_object(partKeys, partNodes)};
    if ~isempty(base)
        docKeys{end + 1} = 'base';
        docNodes{end + 1} = record_text(base.file);
    end
    if ~isempty(omitted)
        docKeys{end + 1} = 'omitted';
        docNodes{end + 1} = record_entry(omitted, '.omitted');
    end
    text = record_emit(record_object(docKeys, docNodes));
    return
end
partNodes = [partNodes, {struct_node(groups.globals.k, groups.globals.v), ...
    struct_node(groups.appdata.k, groups.appdata.v)}];
if ~isempty(omitted)
    partKeys{end + 1} = 'omitted';
    partNodes{end + 1} = record_entry(omitted, '.omitted');
end
text = record_emit(record_object({'record', 'value'}, ...
    {record_text('osprey-mml-record/1'), struct_node(partKeys, partNodes)}));
end

function node = chain_node(names, kinds, twins, nodes, i)
switch kinds{i}
    case 'base'
        node = record_object({'$base'}, {record_true()});
    case 'same'
        node = record_object({'$same'}, {record_text(names{twins(i)})});
    otherwise
        node = nodes{i};
end
end

function node = struct_node(fields, items)
% The writer node of a 1x1 struct whose field nodes are already made.
codes = cell(1, numel(fields));
for j = 1:numel(fields)
    codes{j} = double(fields{j});
end
node = record_object({'class', 'size', 'fields', 'elements'}, ...
    {record_text('struct'), record_ints([1, 1]), record_texts(codes), ...
    record_list({record_list(items)})});
end
