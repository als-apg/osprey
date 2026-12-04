function varargout = mml_stub_link(name, varargin)
%MML_STUB_LINK Stand in for one link entry: record a write, answer a read.
%
%   [...] = MML_STUB_LINK(NAME, ...) is what the stand-in of the link entry
%   NAME calls, with the entry's own arguments. The configuration
%   (MML_STUB_ARM) gives NAME its kind:
%
%   write, write_nowait  NAME(CHANNELS, VALUE, TYPE): one record per channel,
%       writes/NNNN.json with link (NAME), channel, value (the channel's row
%       of VALUE: its row, its cell, or VALUE whole when it has one row),
%       type (TYPE, or ''), wait ('wait' or 'nowait'), site (the write's
%       source site), stack (the caller's stack without the stand-ins'
%       frames) and entry (the outermost pending generic entry the stack
%       still holds: n, breakpoint, site, source and inputs; n 0 and empty
%       fields when there is none). A channel that a channel rule matches
%       is recorded with MML_RECORD_CREDENTIAL(site) as its value.
%   read  [VALUE, TS] = NAME(CHANNELS, N, TYPE): per channel, the value last
%       written to it; else, through the monitor partners, the value last
%       written to the partner channel of the same AO family and device;
%       else the condition's reading; else, when the configuration sets
%       default_readings 'zero', the default: a double zero, one row per
%       channel with N columns (one when N is 0 or not given), as the link's
%       get returns a numeric zero. VALUE is a cell of texts for TYPE 'char'
%       (the default reads '0', the text the link returns for a numeric zero),
%       a numeric matrix (a row per channel) when every value is numeric of
%       one length, and a cell column otherwise. TS is zero.
%       Each defaulted read is counted in defaults/NNNN.json, one record per
%       channel and source site: link, channel, type, elements (N), site,
%       stack (of the first such read), count and last (the number of the
%       session's latest defaulted read that was this one). The record is
%       written again at each read, so a session ended by its time limit
%       still holds every count, and the read with the highest last is the
%       one the session was at.
%   any other kind  a fault.
%
%   A read with no value and no default and a call of a name of any other
%   kind is written to the fault log (faults/NNNN.json) and raises
%   mml_stub:read or mml_stub:link in the stand-in, where the observer sees
%   it as a caught error (or the entry as uncaught) and the caller's catch
%   takes it. When
%   the stand-in itself fails, the session stops (stop.json, status
%   'broken', exit status 9).
%
%   See also MML_STUB_ARM, MML_STUB_ENTRY, MML_STUB_PROMPT.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
out = {};
fault = [];
try
    [out, fault] = link(name, varargin);
catch err
    stubs_stop('broken', struct('name', name, 'identifier', err.identifier, ...
        'message', err.message, 'stack', {error_sites(err)}));
end
clear restore
if ~isempty(fault)
    error(fault.identifier, '%s', fault.message);
end
varargout = out(1:min(numel(out), max(nargout, 1)));
end

function [out, fault] = link(name, args)
out = {};
fault = [];
S = stubs_state('get');
kind = '';
if isKey(S.link, name)
    kind = S.link(name);
end
switch kind
    case {'write', 'write_nowait'}
        write(name, kind, args);
    case 'read'
        [out, fault] = read(name, args);
    otherwise
        message = sprintf('the link entry %s has no stand-in behaviour', name);
        stubs_fault('link', name, '', message);
        fault = struct('identifier', 'mml_stub:link', 'message', message);
end
end

function write(name, kind, args)
[sites, source] = stubs_sites();
S = stubs_state('get');
S.pending = stubs_pending(S.pending, sites);
stubs_state('set', S);
entry = struct('n', 0, 'breakpoint', '', 'site', '', 'source', '', 'inputs', struct());
if ~isempty(S.pending)
    [~, o] = min([S.pending.depth]);
    p = S.pending(o);
    entry = struct('n', p.n, 'breakpoint', p.breakpoint, 'site', p.site, ...
        'source', p.source, 'inputs', p.inputs);
end
channels = channel_list(args{1});
value = [];
if numel(args) >= 2
    value = args{2};
end
type = '';
if numel(args) >= 3 && ischar(args{3})
    type = args{3};
end
wait = 'wait';
if strcmp(kind, 'write_nowait')
    wait = 'nowait';
end
for i = 1:numel(channels)
    v = row_of(value, i, numel(channels));
    recorded = v;
    for r = 1:numel(S.rules)
        if ~isempty(regexp(channels{i}, S.rules(r).pattern, 'once'))
            recorded = mml_record_credential(S.rules(r).site);
            break
        end
    end
    stubs_write('writes', struct('link', name, 'channel', channels{i}, ...
        'value', {recorded}, 'type', type, 'wait', wait, 'site', source, ...
        'stack', {sites}, 'entry', entry));
    S = stubs_state('get');
    S.written(channels{i}) = v;
    stubs_state('set', S);
end
end

function [out, fault] = read(name, args)
out = {};
fault = [];
S = stubs_state('get');
channels = channel_list(args{1});
type = '';
if numel(args) >= 3 && ischar(args{3})
    type = args{3};
end
elements = 0;
if numel(args) >= 2 && isnumeric(args{2}) && isscalar(args{2}) && args{2} >= 1
    elements = double(args{2});
end
values = cell(numel(channels), 1);
for i = 1:numel(channels)
    [values{i}, found] = reading(S, channels{i});
    if ~found && strcmp(S.defaults, 'zero')
        values{i} = zeros(1, max(elements, 1));
        defaulted(name, channels{i}, type, elements);
    elseif ~found
        message = sprintf('no value to read for channel %s', channels{i});
        stubs_fault('read', name, channels{i}, message);
        fault = struct('identifier', 'mml_stub:read', 'message', message);
        return
    end
end
if strcmpi(type, 'char')
    value = cellfun(@as_text, values, 'UniformOutput', false);
elseif all(cellfun(@(v) (isnumeric(v) || islogical(v)) && ~isempty(v), values)) ...
        && numel(unique(cellfun(@numel, values))) == 1
    value = cell2mat(cellfun(@(v) double(reshape(v, 1, [])), values, 'UniformOutput', false));
else
    value = values;
end
out = {value, complex(zeros(numel(channels), 1), zeros(numel(channels), 1))};
end

function defaulted(name, channel, type, elements)
% Count one defaulted read of CHANNEL in its record of defaults/.
[sites, source] = stubs_sites();
S = stubs_state('get');
S.defaulted_reads = S.defaulted_reads + 1;
key = [channel newline source];
if isKey(S.defaulted, key)
    d = S.defaulted(key);
    d.rec.count = d.rec.count + 1;
    d.rec.last = S.defaulted_reads;
    stubs_state('set', S);
    stubs_write('defaults', d.rec, d.n);
else
    d.rec = struct('link', name, 'channel', channel, 'type', type, ...
        'elements', elements, 'site', source, 'stack', {sites}, ...
        'count', 1, 'last', S.defaulted_reads);
    stubs_state('set', S);
    d.n = stubs_write('defaults', d.rec);
end
S = stubs_state('get');
S.defaulted(key) = d;
stubs_state('set', S);
end

function [value, found] = reading(S, channel)
% The value a read of CHANNEL returns, and whether there is one.
value = [];
found = true;
if isKey(S.written, channel)
    value = S.written(channel);
    return
end
partner = partner_of(S, channel);
if ~isempty(partner) && isKey(S.written, partner)
    value = S.written(partner);
    return
end
if isKey(S.readings, channel)
    value = S.readings(channel);
    return
end
found = false;
end

function partner = partner_of(S, channel)
% The channel whose last write a read of CHANNEL returns, through the AO.
partner = '';
if isempty(S.partners)
    return
end
AO = getappdata(0, 'AcceleratorObjects');
if ~isstruct(AO) || ~isscalar(AO)
    return
end
families = fieldnames(AO);
for f = 1:numel(families)
    F = AO.(families{f});
    if ~isstruct(F) || ~isscalar(F)
        continue
    end
    for p = 1:numel(S.partners)
        a = S.partners(p).read;
        b = S.partners(p).from;
        if ~(has_channels(F, a) && has_channels(F, b))
            continue
        end
        here = channel_list(F.(a).ChannelNames);
        i = find(strcmp(here, channel), 1);
        if isempty(i)
            continue
        end
        there = channel_list(F.(b).ChannelNames);
        j = i;
        if isfield(F.(a), 'DeviceList') && isfield(F.(b), 'DeviceList') ...
                && size(F.(a).DeviceList, 1) == numel(here)
            j = find(ismember(F.(b).DeviceList, F.(a).DeviceList(i, :), 'rows'), 1);
        end
        if ~isempty(j) && j <= numel(there)
            partner = there{j};
            return
        end
    end
end
end

function yes = has_channels(F, field)
yes = isfield(F, field) && isstruct(F.(field)) && isscalar(F.(field)) ...
    && isfield(F.(field), 'ChannelNames');
end

function list = channel_list(x)
% The channel names of a link call, as a cell column without trailing blanks.
if ischar(x)
    list = cellstr(x);
elseif isstring(x)
    list = cellstr(x(:));
elseif iscell(x)
    list = cellfun(@(c) deblank(char(c)), x(:), 'UniformOutput', false);
else
    error('mml_stub:channels', 'the channel names are a %s', class(x));
end
end

function v = row_of(value, i, n)
% The value the link writes to the I-th of N channels.
if iscell(value)
    if numel(value) == n
        v = value{i};
    elseif numel(value) == 1
        v = value{1};
    else
        v = value;
    end
elseif n > 1 && size(value, 1) == n
    v = value(i, :);
else
    v = value;
end
end

function t = as_text(v)
if ischar(v)
    t = v;
elseif isstring(v)
    t = char(v);
else
    t = num2str(v);
end
end

function sites = error_sites(err)
sites = cell(1, numel(err.stack));
for k = 1:numel(err.stack)
    [~, sites{k}] = mml_observe_where(err.stack(k).file, err.stack(k).line);
end
end
