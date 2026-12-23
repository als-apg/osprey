function mml_observe_entry(expression)
%MML_OBSERVE_ENTRY Run the session's entry and end the session.
%
%   MML_OBSERVE_ENTRY(EXPRESSION) evaluates EXPRESSION in the base workspace.
%   An error that leaves it is recorded as 'uncaught' (its site, identifier,
%   masked message and stack). The session then ends with end.json:
%
%     status   'ok'; 'uncaught'; 'failed' when a record point never fired
%     uncaught site, identifier, message and stack of the uncaught error
%              ('' and an empty stack when there was none)
%     hits     the number of hits written under hits/
%     fired    the breakpoint ids that fired, sorted, and fired_count the
%              number of times each fired
%     missing  the record points that never fired
%     matlab   the MATLAB version
%
%   With the configuration's exit set, MATLAB exits: 0 ok, 1 uncaught,
%   7 failed. The observer's own try here is the one try the hit line leaves
%   out: the error it catches is the uncaught one.
%
%   See also MML_OBSERVE_ARM, MML_OBSERVE_HIT.

status = 'ok';
uncaught = struct('site', '', 'identifier', '', 'message', '', 'stack', {cell(1, 0)});
try
    evalin('base', expression);
catch err
    dbclear('if', 'caught error');
    status = 'uncaught';
    sites = cell(1, numel(err.stack));
    for k = 1:numel(err.stack)
        [~, sites{k}] = mml_observe_where(err.stack(k).file, err.stack(k).line);
    end
    site = '';
    if ~isempty(sites)
        site = sites{1};
    end
    uncaught = struct('site', site, 'identifier', err.identifier, ...
        'message', mml_observe_mask(err.message), 'stack', {sites});
end
dbclear('if', 'caught error');
S = observe_state('get');
if isfield(S, 'pending') && ~isempty(S.pending)
    % A caught hit whose step never stopped again: written without its error.
    S.hits = S.hits + 1;
    S.pending.n = S.hits;
    observe_write(sprintf('hits/%04d.json', S.hits), S.pending);
    S.pending = [];
    observe_state('set', S);
end
ids = sort(keys(S.fired));
counts = zeros(1, numel(ids));
missing = cell(1, 0);
kinds = containers.Map('KeyType', 'char', 'ValueType', 'char');
armed = values(S.armed);
for k = 1:numel(armed)
    kinds(armed{k}.id) = armed{k}.kind;
end
for k = 1:numel(ids)
    counts(k) = S.fired(ids{k});
    if counts(k) == 0 && strcmp(kinds(ids{k}), 'record_point')
        missing{end + 1} = ids{k}; %#ok<AGROW>
    end
end
fired = ids(counts > 0);
fired_count = counts(counts > 0);
if strcmp(status, 'ok') && ~isempty(missing)
    status = 'failed';
end
observe_write('end.json', struct('status', status, 'uncaught', uncaught, ...
    'hits', S.hits, 'fired', {reshape(fired, 1, [])}, 'fired_count', fired_count, ...
    'missing', {missing}, 'matlab', version()));
if S.config.exit
    codes = struct('ok', 0, 'uncaught', 1, 'failed', 7);
    exit(codes.(status));
end
end
