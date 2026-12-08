function [roots, armed] = mml_observe_roots(config)
%MML_OBSERVE_ROOTS Set, or return, the roots a site is written from.
%
%   ROOTS = MML_OBSERVE_ROOTS(CONFIG) sets the roots MML_OBSERVE_WHERE
%   classes a file by, and returns them. CONFIG is a struct with the fields:
%
%     copy     the copy root (class 'copy', token <copy>)
%     harness  the harness root (class 'harness', token <harness>)
%     stubs    the stub folders (class 'stubs'), a list; the token of a
%              stub folder is its path from the innermost other root
%
%   The MATLAB root and the session folder ($MML_SESSION) are roots too,
%   with tokens <matlabroot> and <session>. The roots are sorted innermost
%   first.
%
%   MML_OBSERVE_ARM calls it with the observer's configuration. A session
%   that does not arm the observer gets its roots through the stand-ins'
%   configuration (MML_STUB_ARM, entry roots), so a site has one form in
%   both kinds of session.
%
%   [ROOTS, ARMED] = MML_OBSERVE_ROOTS() changes nothing. It returns the
%   roots now set and whether the observer is armed.
%
%   See also MML_OBSERVE_WHERE, MML_OBSERVE_ARM, MML_STUB_ARM.

S = observe_state('get');
if nargin == 0
    roots = S.roots;
    armed = ~isempty(S.config);
    return
end
roots = roots_of(config);
S.roots = roots;
observe_state('set', S);
armed = ~isempty(S.config);
end

function r = roots_of(config)
p = @(x) regexprep(strrep(x, '\', '/'), '/+$', '');
r = struct('path', p(config.copy), 'class', 'copy', 'token', '<copy>');
r(end + 1) = struct('path', p(config.harness), 'class', 'harness', 'token', '<harness>');
r(end + 1) = struct('path', p(matlabroot), 'class', 'matlabroot', 'token', '<matlabroot>');
if ~isempty(getenv('MML_SESSION'))
    r(end + 1) = struct('path', p(getenv('MML_SESSION')), 'class', 'session', 'token', '<session>');
end
tokened = r;
stubs = config.stubs;
if ischar(stubs)
    stubs = {stubs};
end
for k = 1:numel(stubs)
    s = p(stubs{k});
    token = s;
    best = 0;
    for j = 1:numel(tokened)
        q = tokened(j).path;
        if numel(q) > best && strncmp(s, [q '/'], numel(q) + 1)
            best = numel(q);
            token = [tokened(j).token s(numel(q) + 1:end)];
        end
    end
    r(end + 1) = struct('path', s, 'class', 'stubs', 'token', token); %#ok<AGROW>
end
[~, order] = sort(cellfun(@numel, {r.path}), 'descend');
r = r(order);
end
