function varargout = mml_stub_prompt(name, varargin)
%MML_STUB_PROMPT Stand in for one prompt function: answer from the condition.
%
%   [...] = MML_STUB_PROMPT(NAME, ...) is what the stand-in of the prompt
%   function NAME calls, with its own arguments. The answer is the one the
%   condition gives the call site, read by the kind of NAME (MML_STUB_ARM):
%
%     kind     'first'           'second'           'cancel'   {item: N}
%     buttons  the first button  the second button  ''         -
%     fields   the defaults      -                  {}         -
%     list     1 and 1           -                  [] and 0   N and 1
%     choice   1                 2                  0          N
%     text     no answer         -                  no answer  -
%     wait     returns           -                  returns    -
%
%   {value: V} returns V (a list: V and 1). {sequence: [A, ...]} gives its
%   Kth answer to the Kth call at the site. {panel: {TAG: V, ...}} (wait)
%   sets the figure's controls of tag TAG to V, then returns. A pass (kind
%   'pass', a step of a loop) runs the built-in function and counts its
%   calls at the site; {stop: {after_passes: N, control: TAG}} presses the
%   control TAG at the Nth. A pass with no answer only passes. Each answer
%   is written to prompts/NNNN.json (name, site, answer, value; call for a
%   sequence and a stop; the panel's controls, the stop's control). No
%   answer, 'not-reached', an answer of no known kind or one the kind
%   cannot give is a fault: it is written to the fault log and raises
%   mml_stub:prompt in the stand-in. See MML_STUB_ARM for the forms.
%
%   See also MML_STUB_ARM, MML_STUB_LINK.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
out = {};
fault = []; after = [];
try
    [out, fault, after] = prompt(name, varargin);
catch err
    sites = cell(1, numel(err.stack));
    for k = 1:numel(err.stack)
        [~, sites{k}] = mml_observe_where(err.stack(k).file, err.stack(k).line);
    end
    stubs_stop('broken', struct('name', name, 'identifier', err.identifier, ...
        'message', err.message, 'stack', {sites}));
end
clear restore
if ~isempty(fault)
    error(fault.identifier, '%s', fault.message);
end
if ~isempty(after)
    % A pass: the stop control is pressed, then the built-in function runs,
    % both as the observed program would run them (no stand-in quiet held).
    if ~isempty(after.control)
        press(after.control);
    end
    [varargout{1:nargout}] = builtin(name, varargin{:});
    return
end
varargout = out(1:min(numel(out), max(nargout, 1)));
end

function [out, fault, after] = prompt(name, args)
fault = [];
after = [];
S = stubs_state('get');
sites = stubs_sites();
site = '';
if ~isempty(sites)
    site = sites{1};
end
kind = '';
if isKey(S.prompt, name)
    kind = S.prompt(name);
end
answer = [];
if isKey(S.answers, site)
    answer = S.answers(site);
end
call = 1;
if ~isempty(site)
    if isKey(S.visits, site)
        call = S.visits(site) + 1;
    end
    S.visits(site) = call;
end
if strcmp(kind, 'pass')
    out = {};
    [rec, control, problem] = pass(answer, call);
    if isempty(problem)
        after = struct('control', control);
    end
else
    [out, rec, problem] = reply(kind, answer, args, call);
end
if isempty(problem)
    if ~isempty(rec)
        stubs_write('prompts', joined(struct('name', name, 'site', site), rec));
    end
    return
end
message = sprintf('the prompt %s at %s %s', name, site, problem);
stubs_fault('prompt', name, site, message);
fault = struct('identifier', 'mml_stub:prompt', 'message', message);
out = {};
after = [];
end

function rec = joined(rec, more)
% REC with the fields of MORE after its own.
names = fieldnames(more);
for k = 1:numel(names)
    rec.(names{k}) = more.(names{k});
end
end

function [out, rec, problem] = reply(kind, answer, args, call)
% The answer of a prompt of KIND to the CALLth call at its site; REC is the
% record of the answer, PROBLEM '' when answered.
out = {};
rec = [];
step = [];
if isstruct(answer) && isscalar(answer) && isequal(fieldnames(answer), {'sequence'})
    list = answer.sequence;
    if isstruct(list)
        list = num2cell(list);
    elseif ~iscell(list)
        list = {list};
    end
    if call > numel(list)
        problem = sprintf('is call %d at its site, and its sequence has %d answers', ...
            call, numel(list));
        return
    end
    answer = list{call};
    step = call;
end
[out, label, extra, problem] = respond(kind, answer, args);
if ~isempty(problem)
    return
end
rec = struct('answer', label, 'value', {out});
if ~isempty(step)
    rec.call = step;
end
rec = joined(rec, extra);
end

function [out, label, extra, problem] = respond(kind, answer, args)
% The outputs for ANSWER by the prompt's KIND; PROBLEM is '' when answered.
% EXTRA holds the fields the record adds for the answer.
out = {};
label = '';
extra = struct();
problem = '';
if isempty(answer)
    problem = 'has no answer';
    return
end
if isstruct(answer)
    names = fieldnames(answer);
    if ~isscalar(answer) || numel(names) ~= 1
        problem = 'has an answer of no known kind';
        return
    end
    label = names{1};
    given = answer.(label);
    switch label
        case 'value'
            switch kind
                case 'list'
                    out = {given, double(~isempty(given))};
                case 'wait'
                    out = {};
                otherwise
                    out = {given};
            end
        case 'item'
            count = options(kind, args);
            if ~isnumeric(given) || ~isscalar(given) || given < 1 || given ~= round(given)
                problem = 'has an item that is no whole number from 1';
            elseif ~any(strcmp(kind, {'list', 'choice'}))
                problem = cannot(label, kind);
            elseif given > count
                problem = sprintf('has the item %d of %d', given, count);
            elseif strcmp(kind, 'list')
                out = {double(given), 1};
            else
                out = {double(given)};
            end
        case 'panel'
            if strcmp(kind, 'wait')
                problem = panel(given, args);
                extra = struct('controls', given);
            else
                problem = cannot(label, kind);
            end
        otherwise
            problem = sprintf('has the answer %s, which is no answer kind', label);
    end
    if ~isempty(problem)
        label = '';
        out = {};
        extra = struct();
    end
    return
end
if ~ischar(answer)
    problem = 'has an answer that is no text and no object';
    return
end
label = answer;
switch [kind ':' answer]
    case 'buttons:first'
        if numel(args) >= 4 && ischar(args{3})
            out = {args{3}};
        else
            out = {'Yes'};
        end
    case 'buttons:second'
        if numel(args) < 4
            out = {'No'};
        elseif numel(args) >= 5 && ischar(args{4})
            % The buttons are the arguments from the third; the last is the default.
            out = {args{4}};
        else
            problem = 'has the answer ''second'' and names one button';
        end
    case 'buttons:cancel'
        out = {''};
    case 'fields:first'
        if numel(args) >= 4
            out = {args{4}};
        else
            out = {repmat({''}, numel(cellstr(args{1})), 1)};
        end
    case 'fields:cancel'
        out = {{}};
    case 'list:first'
        out = {1, 1};
    case 'list:cancel'
        out = {[], 0};
    case 'choice:first'
        out = {1};
    case 'choice:second'
        if options(kind, args) >= 2
            out = {2};
        else
            problem = 'has the answer ''second'' and names one choice';
        end
    case 'choice:cancel'
        out = {0};
    case {'wait:first', 'wait:cancel'}
        out = {};
    otherwise
        if strcmp(answer, 'not-reached')
            problem = 'is not to be reached';
        elseif ~any(strcmp(answer, {'first', 'second', 'cancel'}))
            problem = sprintf('has the answer ''%s'', which is no answer kind', answer);
        else
            problem = cannot(['''' answer ''''], kind);
        end
end
if ~isempty(problem)
    label = '';
    out = {};
end
end

function problem = cannot(label, kind)
problem = sprintf('has the answer %s, which a %s prompt cannot give', label, kind);
end

function count = options(kind, args)
% How many items a list or a choice prompt offers (Inf when its arguments
% do not say).
count = Inf;
switch kind
    case 'choice'
        if numel(args) >= 2 && iscell(args{2})
            count = numel(args{2});
        else
            count = numel(args) - 1;
        end
    case 'list'
        for k = 1:2:numel(args) - 1
            if ischar(args{k}) && strcmpi(args{k}, 'ListString')
                count = numel(cellstr(args{k + 1}));
            end
        end
end
end

function problem = panel(given, args)
% Set the controls the panel answer GIVEN names in the figure the wait is
% for (its first argument's figure, else the current figure). Every
% control is found and its value checked before any is set.
problem = '';
if ~isstruct(given) || ~isscalar(given)
    problem = 'has a panel that is no object of tags';
    return
end
fig = [];
if ~isempty(args) && isscalar(args{1}) && isgraphics(args{1})
    fig = ancestor(args{1}, 'figure');
end
if isempty(fig)
    fig = get(groot, 'CurrentFigure');
end
if isempty(fig)
    problem = 'has a panel and no figure to set it in';
    return
end
tags = fieldnames(given);
targets = cell(numel(tags), 3);
for k = 1:numel(tags)
    found = findall(fig, 'Tag', tags{k});
    if numel(found) ~= 1
        problem = sprintf('finds %d controls of tag %s in its figure, not one', ...
            numel(found), tags{k});
        return
    end
    [property, value, problem] = setting(found, given.(tags{k}), tags{k});
    if ~isempty(problem)
        return
    end
    targets(k, :) = {found, property, value};
end
for k = 1:numel(tags)
    set(targets{k, 1}, targets{k, 2}, targets{k, 3});
end
end

function [property, value, problem] = setting(h, value, tag)
% The property of control H that VALUE sets: a text is the String, or the
% item of that text in a menu or a list; a number or a logical the Value.
property = '';
problem = '';
style = '';
if isprop(h, 'Style')
    style = get(h, 'Style');
end
if ischar(value) && any(strcmp(style, {'popupmenu', 'listbox'}))
    index = find(strcmp(cellstr(get(h, 'String')), value), 1);
    if isempty(index)
        problem = sprintf('has no item %s in the control of tag %s', value, tag);
        return
    end
    property = 'Value';
    value = index;
elseif ischar(value)
    property = 'String';
elseif (isnumeric(value) || islogical(value)) && ~isempty(value)
    property = 'Value';
    value = double(value);
else
    problem = sprintf('has a value for the control of tag %s that is no text and no number', tag);
    return
end
if ~isprop(h, property)
    problem = sprintf('sets %s, which the control of tag %s has not', property, tag);
end
end

function [rec, control, problem] = pass(answer, call)
% The CALLth pass at a site of the loop: with a stop answer, CONTROL is the
% control to press at the pass it names, and REC the record of that press.
rec = [];
control = [];
problem = '';
if isempty(answer)
    return
end
if ischar(answer)
    if strcmp(answer, 'not-reached')
        problem = 'is not to be reached';
    elseif any(strcmp(answer, {'first', 'second', 'cancel'}))
        problem = cannot(['''' answer ''''], 'pass');
    else
        problem = sprintf('has the answer ''%s'', which is no answer kind', answer);
    end
    return
end
if ~isstruct(answer) || ~isscalar(answer) || numel(fieldnames(answer)) ~= 1
    problem = 'has an answer of no known kind';
    return
end
label = fieldnames(answer);
label = label{1};
if ~strcmp(label, 'stop')
    if any(strcmp(label, {'value', 'item', 'sequence', 'panel'}))
        problem = cannot(label, 'pass');
    else
        problem = sprintf('has the answer %s, which is no answer kind', label);
    end
    return
end
stop = answer.stop;
if ~isstruct(stop) || ~isscalar(stop) || ~isfield(stop, 'after_passes') ...
        || ~isfield(stop, 'control') || ~ischar(stop.control) || isempty(stop.control)
    problem = 'has a stop that names no after_passes and control';
    return
end
n = stop.after_passes;
if ~isnumeric(n) || ~isscalar(n) || n < 1 || n ~= round(n)
    problem = 'has a stop whose after_passes is no whole number from 1';
    return
end
if call ~= n
    return
end
found = findall(groot, 'Tag', stop.control);
if numel(found) ~= 1
    problem = sprintf('finds %d controls of tag %s at pass %d, not one', ...
        numel(found), stop.control, call);
    return
end
if ~toggles(found) && ~(isprop(found, 'Callback') && has_callback(get(found, 'Callback')))
    problem = sprintf('presses the control of tag %s, which has no callback', stop.control);
    return
end
control = found;
rec = struct('answer', 'stop', 'value', {{}}, 'call', call, 'control', stop.control);
end

function yes = toggles(h)
yes = isprop(h, 'Style') && any(strcmp(get(h, 'Style'), ...
    {'togglebutton', 'checkbox', 'radiobutton'}));
end

function yes = has_callback(callback)
yes = isa(callback, 'function_handle') || (iscell(callback) && ~isempty(callback)) ...
    || (ischar(callback) && ~isempty(callback));
end

function press(h)
% Press the control H as a user would: a toggle is set to its Max, then
% its callback runs. An error of the callback is the observed program's.
if toggles(h)
    set(h, 'Value', get(h, 'Max'));
end
if ~isprop(h, 'Callback')
    return
end
callback = get(h, 'Callback');
if isa(callback, 'function_handle')
    callback(h, []);
elseif iscell(callback) && ~isempty(callback)
    feval(callback{1}, h, [], callback{2:end});
elseif ischar(callback) && ~isempty(callback)
    evalin('base', callback);
end
end
