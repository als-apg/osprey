function varargout = mml_stub_prompt(name, varargin)
%MML_STUB_PROMPT Stand in for one prompt function: answer from the condition.
%
%   [...] = MML_STUB_PROMPT(NAME, ...) is what the stand-in of the prompt
%   function NAME calls, with the prompt's own arguments. The answer is the
%   condition's answer for the prompt's call site (the frame that called
%   the stand-in), by the kind the configuration gives NAME (MML_STUB_ARM):
%
%     kind      'first'                          'cancel'
%     buttons   the first button ('Yes' when     ''
%               the call names none)
%     fields    the default answers, or one ''   {}
%               per field
%     list      1 and 1 (index, selected)        [] and 0
%     choice    1                                0
%     text      no answer                        no answer
%     wait      returns                          returns
%
%   An answer {value: V} returns V (for a list, V and 1 when V is not
%   empty). Each answered prompt is written to prompts/NNNN.json: name,
%   site (the call site), answer ('first', 'cancel' or 'value') and value
%   (what the stand-in returns, a list).
%
%   A prompt with no answer, with 'not-reached', or with an answer its kind
%   has no meaning for is a fault: it is written to the fault log and
%   raises mml_stub:prompt in the stand-in.
%
%   See also MML_STUB_ARM, MML_STUB_LINK.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
out = {};
fault = [];
try
    [out, fault] = prompt(name, varargin);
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
varargout = out(1:min(numel(out), max(nargout, 1)));
end

function [out, fault] = prompt(name, args)
fault = [];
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
[out, label, problem] = respond(kind, answer, args);
if isempty(problem)
    stubs_write('prompts', struct('name', name, 'site', site, 'answer', label, ...
        'value', {out}));
    return
end
message = sprintf('the prompt %s at %s %s', name, site, problem);
stubs_fault('prompt', name, site, message);
fault = struct('identifier', 'mml_stub:prompt', 'message', message);
out = {};
end

function [out, label, problem] = respond(kind, answer, args)
% The outputs for ANSWER by the prompt's KIND; PROBLEM is '' when answered.
out = {};
label = '';
problem = '';
if isempty(answer)
    problem = 'has no answer';
    return
end
if isstruct(answer) && isfield(answer, 'value')
    label = 'value';
    switch kind
        case 'list'
            out = {answer.value, double(~isempty(answer.value))};
        case 'wait'
            out = {};
        otherwise
            out = {answer.value};
    end
    return
end
if ~ischar(answer)
    problem = 'has an answer that is no text and no {value}';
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
    case 'choice:cancel'
        out = {0};
    case {'wait:first', 'wait:cancel'}
        out = {};
    otherwise
        if strcmp(answer, 'not-reached')
            problem = 'is not to be reached';
        else
            problem = sprintf('has the answer ''%s'', which a %s prompt cannot give', answer, kind);
        end
        label = '';
end
end
