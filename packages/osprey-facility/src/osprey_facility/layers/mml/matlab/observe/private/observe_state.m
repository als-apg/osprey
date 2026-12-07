function varargout = observe_state(op, value)
%OBSERVE_STATE The observer's session state, kept in one locked persistent.
%
%   S = OBSERVE_STATE('get') returns the state; OBSERVE_STATE('set', S)
%   replaces it. The state is never a global or root application data, so it
%   never enters a recorded state. The file is locked (mlock), so a CLEAR in
%   the code under observation does not drop it.

persistent S
mlock
if isempty(S)
    S = struct('config', [], 'roots', struct('path', {}, 'class', {}, 'token', {}), ...
        'armed', containers.Map('KeyType', 'char', 'ValueType', 'any'), ...
        'fired', containers.Map('KeyType', 'char', 'ValueType', 'double'), ...
        'ranges', containers.Map('KeyType', 'char', 'ValueType', 'any'), ...
        'mask', {cell(0, 2)}, 'out', '', 'hits', 0, 'pending', []);
end
switch op
    case 'get'
        varargout{1} = S;
    case 'set'
        S = value;
    otherwise
        error('mml_observe:state', 'unknown state operation %s', op);
end
end
