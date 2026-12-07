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
%               (record_nowait: a put that does not wait) or 'call'
%               (record_call: any other call)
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
%
%   The record is written before the call and written again when the call
%   has ended, so a session that ends inside the library's function still
%   holds the call. A name of kind record_pass is passed on with no record.
%
%   No value is masked here. A file made from these records for a
%   repository masks by channel where it is written.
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

watch = onCleanup(@() ended(name, number, rec, 'raised'));
if n == 0
    out = no_output(pass, args);
else
    out = cell(1, n);
    [out{:}] = pass(args{:});
end
ended(name, number, rec, 'returned');
end

function ended(name, number, rec, outcome)
% Write the outcome of a call, once: the first of the return and the
% clean-up of the recorder's frame. The clean-up finds the name still in
% flight only when the library's function did not return.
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
kinds = struct('record_wait', 'wait', 'record_nowait', 'nowait', 'record_call', 'call');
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
number = stubs_write('calls', rec);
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
