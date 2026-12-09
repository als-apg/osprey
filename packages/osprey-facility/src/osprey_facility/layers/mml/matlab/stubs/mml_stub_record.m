function out = mml_stub_record(name, n, args)
%MML_STUB_RECORD Record one call of a recorded name and pass it on.
%
%   OUT = MML_STUB_RECORD(NAME, N, ARGS) is what the recorder of the link
%   name NAME calls, with the number N of outputs its caller asked for and
%   the cell ARGS of the arguments it was given. The call is recorded, then
%   the function NAME of the library folder (MML_STUB_ARM) is called with
%   ARGS unchanged, and OUT is the cell of what it returned. The recorder
%   answers nothing itself and catches nothing: an error of the library's
%   function passes through it untouched, so the caller and the observer
%   see it once, where it was raised.
%
%   The configuration gives NAME its kind. The record is calls/NNNN.json:
%
%     link      NAME
%     kind      'wait' (kind record_wait: a put that waits), 'nowait'
%               (record_nowait: a put that does not wait), 'read'
%               (record_read: a get whose returned values are recorded) or
%               'call' (record_call: any other call)
%     channels  the channel names of the call, a cell column: the first
%               argument when it is a text, a string array or a cell of
%               texts; empty otherwise
%     args      ARGS, as passed: names and values, no value replaced
%     outputs   N
%     site      the call's source site
%     stack     the caller's stack without the recorder's frames
%     entry     the outermost pending generic entry the stack still holds
%               (n, breakpoint, site, source and inputs; n 0 and empty
%               fields when there is none)
%     outcome   'pending' while the library's function runs, then
%               'returned', or 'raised' when it ended by an error (the
%               observer's record of the error holds what it was)
%     readings  kind 'read' only: a 1xN struct array, one element per
%               channel of the call in the order of channels, with channel
%               (the name) and value (the channel's row of the first value
%               the library returned: its row, its cell, its element of a
%               vector with one element per channel, or the value whole).
%               Empty (1x0) while the call is pending, when it was raised,
%               when it names no channel and when the library returned
%               nothing. A record of another kind has no such field
%
%   The record is written before the call and written again when the call
%   has ended, so a session that ends inside the library's function still
%   holds the call. A name of kind record_pass is passed on with no record.
%
%   No argument is masked by channel here. A file made from these records
%   for a repository masks by channel where it is written. A reading of a
%   channel that a channel rule matches (channel_rules of MML_STUB_ARM) is
%   recorded with MML_RECORD_CREDENTIAL(site) as its value, as a write of
%   the stand-ins is; the value itself goes to the caller unchanged. Every
%   text that holds a secret of the mask table is masked where the record
%   is written (STUBS_WRITE), readings included.
%
%   When the recorder itself fails, or the call of NAME comes back to its
%   recorder before it has returned, the session stops (stop.json, status
%   'broken', exit status 9): no call is passed on without its record.
%
%   See also MML_STUB_ARM, MML_STUB_MARK, MML_STUB_PLACE.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
number = 0;
rec = [];
try
    S = stubs_state('get');
    if ~isKey(S.passed, name)
        error('mml_stub:record', 'the name %s is not recorded', name);
    end
    if any(strcmp(S.inflight, name))
        error('mml_stub:record', 'the call of %s came back to its recorder', name);
    end
    pass = S.passed(name);
    [number, rec] = before(name, n, args);
    S = stubs_state('get');
    S.inflight{end + 1} = name;
    stubs_state('set', S);
catch err
    broken(name, err);
end
clear restore

watch = onCleanup(@() ended(name, number, rec, 'raised', {}));
if n == 0
    out = no_output(pass, args);
else
    out = cell(1, n);
    [out{:}] = pass(args{:});
end
ended(name, number, rec, 'returned', out);
end

function ended(name, number, rec, outcome, out)
% Write the outcome of a call, once: the first of the return and the
% clean-up of the recorder's frame. The clean-up finds the name still in
% flight only when the library's function did not return. OUT is what the
% library returned; a record that holds readings takes them from it.
S = stubs_state('get');
at = find(strcmp(S.inflight, name), 1, 'last');
if isempty(at)
    return
end
quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
try
    S.inflight(at) = [];
    stubs_state('set', S);
    if number > 0
        rec.outcome = outcome;
        if isfield(rec, 'readings') && ~isempty(out)
            rec.readings = readings(rec.channels, out{1}, S.rules);
        end
        stubs_write('calls', rec, number);
    end
catch err
    broken(name, err);
end
end

function [number, rec] = before(name, n, args)
% Write the record of a call that has not been made yet.
number = 0;
rec = [];
S = stubs_state('get');
kinds = struct('record_wait', 'wait', 'record_nowait', 'nowait', 'record_call', 'call', ...
    'record_read', 'read');
kind = S.link(name);
if strcmp(kind, 'record_pass')
    return
end
[sites, source] = stubs_sites();
S.pending = stubs_pending(S.pending, sites);
stubs_state('set', S);
entry = struct('n', 0, 'breakpoint', '', 'site', '', 'source', '', 'inputs', struct());
if ~isempty(S.pending)
    [~, o] = min([S.pending.depth]);
    p = S.pending(o);
    entry = struct('n', p.n, 'breakpoint', p.breakpoint, 'site', p.site, ...
        'source', p.source, 'inputs', p.inputs);
end
channels = cell(0, 1);
if ~isempty(args)
    channels = channel_list(args{1});
end
rec = struct('link', name, 'kind', kinds.(kind), 'channels', {channels}, ...
    'args', {reshape(args, 1, [])}, 'outputs', n, 'site', source, 'stack', {sites}, ...
    'entry', entry, 'outcome', 'pending');
if strcmp(kind, 'record_read')
    rec.readings = struct('channel', cell(1, 0), 'value', cell(1, 0));
end
number = stubs_write('calls', rec);
end

function list = readings(channels, value, rules)
% One element per channel of a returned read: the channel and its row of
% VALUE, or the credential marker of the first channel rule that matches.
n = numel(channels);
list = struct('channel', cell(1, n), 'value', cell(1, n));
if n == 0
    return
end
rows = cell(1, n);
for i = 1:n
    rows{i} = row_of(value, i, n);
end
for r = numel(rules):-1:1
    hit = ~cellfun('isempty', regexp(channels, rules(r).pattern, 'once'));
    rows(hit) = {mml_record_credential(rules(r).site)};
end
[list.channel] = channels{:};
[list.value] = rows{:};
end

function v = row_of(value, i, n)
% The value the library returned for the I-th of N channels.
if n == 1
    v = value;
    if iscell(value) && numel(value) == 1
        v = value{1};
    end
elseif iscell(value) && numel(value) == n
    v = value{i};
elseif ~iscell(value) && ismatrix(value) && size(value, 1) == n
    v = value(i, :);
elseif ~iscell(value) && ~ischar(value) && isvector(value) && numel(value) == n
    v = value(i);
else
    v = value;
end
end

function out = no_output(pass, args)
% Call PASS with no output asked for; what it returns all the same is OUT.
pass(args{:});
if exist('ans', 'var')
    out = {ans}; %#ok<NOANS>
else
    out = {};
end
end

function broken(name, err)
sites = cell(1, numel(err.stack));
for k = 1:numel(err.stack)
    [~, sites{k}] = mml_observe_where(err.stack(k).file, err.stack(k).line);
end
stubs_stop('broken', struct('name', name, 'identifier', err.identifier, ...
    'message', err.message, 'stack', {sites}));
end

function list = channel_list(x)
% The channel names of a call, as a cell column; empty when X names none.
list = cell(0, 1);
if ischar(x)
    list = cellstr(x);
elseif isstring(x)
    list = cellstr(x(:));
elseif iscell(x) && all(cellfun(@(c) ischar(c) || (isstring(c) && isscalar(c)), x(:)))
    list = cellfun(@(c) char(c), x(:), 'UniformOutput', false);
end
end
