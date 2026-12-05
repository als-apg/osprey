function step = mml_observe_hit()
%MML_OBSERVE_HIT Record the stop the observed program is at.
%
%   STEP = MML_OBSERVE_HIT() is called by the driver's hit line,
%   "if mml_observe_hit(), dbstep, else, dbcont, end", at each stop.
%
%   A stop at an armed breakpoint (MML_OBSERVE_ARM) is a hit of that
%   breakpoint's kind. A record point or a generic entry calls its recorder
%   with one struct: breakpoint, kind, site, stack, out and workspace (the
%   stopped frame's variables). These hits are never handler or fallback
%   sites. Any other stop is a caught error. Its catching frame is the
%   innermost frame, in any location, whose current line lies inside a try
%   body (MML_OBSERVE_TRYRANGES); the frame's location class is the hit's
%   class, or 'unknown' when a frame met first is a .p or unreadable file.
%   The error that the entry's own try catches is the uncaught one, which
%   MML_OBSERVE_ENTRY records; the hit line leaves it out.
%
%   At a caught-error stop (R2026a, -nodesktop) neither MException.last nor
%   LASTERR holds the error yet: the stop is at the raising line, before the
%   catch runs. So a caught hit is held back and STEP is true: the hit line
%   steps once, onto the catch. At that stop the error is the catch's
%   variable ("catch err") or, for a catch without one, the one LASTERR
%   names (cleared at the raising stop, so never an older error); the held
%   hit takes its identifier and message from it, is written, and STEP is
%   false.
%
%   Each hit is written to hits/NNNN.json as one struct: n, kind, site (the
%   raise site of a caught error, or the breakpoint's site), catch (the
%   catching frame's site), handler (the site of its try), class,
%   identifier, message (masked), stack, breakpoint, recorder and
%   recorder_error (masked). Fields that do not apply are ''.
%
%   See also MML_OBSERVE_ARM, MML_OBSERVE_FRAMES, MML_OBSERVE_TRYRANGES.

step = false;
dbclear('if', 'caught error');
restore = onCleanup(@() dbstop('if', 'caught error'));
S = observe_state('get');
if isempty(S.config)
    return
end
frames = mml_observe_frames();
if isempty(frames)
    return
end
top = frames(1);
key = sprintf('%s:%d', top.file, top.line);
if isfield(S, 'pending') && ~isempty(S.pending)
    % The stop after the step: the caught error is now in the catch.
    rec = S.pending;
    S.pending = [];
    observe_state('set', S);
    if isKey(S.armed, key)
        % The step ran past the catch (a frame it cannot stop in) up to a
        % breakpoint: the held hit is written without its error, and this
        % stop is a hit of its own.
        record(rec);
        S = observe_state('get');
    else
        % The catch's variable lives in the stopped frame, this function's caller.
        name = catch_variable(top);
        err = [];
        if ~isempty(name) && evalin('caller', sprintf('exist(''%s'', ''var'')', name)) == 1
            err = evalin('caller', name);
        end
        [rec.identifier, text] = caught_error(err);
        rec.message = mml_observe_mask(text);
        record(rec);
        return
    end
end
rec = struct('n', 0, 'kind', 'caught', 'site', top.site, 'catch', '', ...
    'handler', '', 'class', '', 'identifier', '', 'message', '', ...
    'stack', {{frames.site}}, 'breakpoint', '', 'recorder', '', 'recorder_error', '');
if isKey(S.armed, key)
    bp = S.armed(key);
    S.fired(bp.id) = S.fired(bp.id) + 1;
    rec.kind = bp.kind;
    rec.breakpoint = bp.id;
    if ~strcmp(bp.kind, 'fallback') && ~isempty(bp.recorder)
        rec.recorder = bp.recorder;
        workspace = struct();
        names = evalin('caller', 'who');
        for k = 1:numel(names)
            workspace.(names{k}) = evalin('caller', names{k});
        end
        info = struct('breakpoint', bp.id, 'kind', bp.kind, 'site', top.site, ...
            'stack', {rec.stack}, 'out', S.out, 'workspace', workspace);
        try
            feval(bp.recorder, info);
        catch err
            rec.recorder_error = mml_observe_mask(err.message);
        end
    end
else
    [rec.catch, rec.handler, rec.class, entry] = catching(frames);
    if entry
        return
    end
    lasterr(''); %#ok<LERR> an unnamed catch sets it; never an older error
    S = observe_state('get');
    S.pending = rec;
    observe_state('set', S);
    step = true;
    return
end
record(rec);
end

function record(rec)
% Number the hit and write it.
S = observe_state('get');
S.hits = S.hits + 1;
observe_state('set', S);
rec.n = S.hits;
observe_write(sprintf('hits/%04d.json', S.hits), rec);
end

function [where, handler, class, entry] = catching(frames)
% The catching frame of a caught error: the innermost frame whose current
% line lies inside a try body. WHERE is its site, HANDLER the site of the
% innermost such try, CLASS its location class. A frame met first whose
% blocks cannot be read (a .p file, an unreadable file) makes the class
% 'unknown'. ENTRY is true when the catching try is MML_OBSERVE_ENTRY's own
% (the error is uncaught; the entry records it).
where = '';
handler = '';
class = '';
entry = false;
for k = 1:numel(frames)
    f = frames(k);
    if strcmp(f.name, 'mml_observe_entry')
        entry = true;
        return
    end
    [ranges, ok] = mml_observe_tryranges(f.file);
    if ~ok
        where = f.site;
        class = 'unknown';
        return
    end
    inside = ranges(ranges(:, 1) <= f.line & f.line <= ranges(:, 2), :);
    if ~isempty(inside)
        [~, handler] = mml_observe_where(f.file, max(inside(:, 1)));
        where = f.site;
        class = f.class;
        return
    end
end
end

function name = catch_variable(top)
% The variable a "catch NAME" at the stopped line names, or ''.
name = '';
try
    lines = splitlines(fileread(top.file));
    if top.line >= 1 && top.line <= numel(lines)
        t = regexp(lines{top.line}, '^\s*catch\s+([A-Za-z]\w*)\s*($|[,;%])', 'tokens', 'once');
        if ~isempty(t)
            name = t{1};
        end
    end
catch
end
end

function [identifier, message] = caught_error(err)
% The caught error: the catch's variable when it holds one, else LASTERR.
if isa(err, 'MException')
    identifier = err.identifier;
    message = err.message;
    return
end
[text, identifier] = lasterr; %#ok<LERR>
% LASTERR's text starts with MATLAB's "Error using <name> (line N)" line.
message = regexprep(text, '^\s*Error (using|in) [^\n]*\n', '', 'once');
end
