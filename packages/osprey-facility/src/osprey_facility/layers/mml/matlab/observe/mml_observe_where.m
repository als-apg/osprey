function [class, site] = mml_observe_where(file, line)
%MML_OBSERVE_WHERE The location class of a file and its site by root token.
%
%   [CLASS, SITE] = MML_OBSERVE_WHERE(FILE, LINE) classes FILE by the
%   innermost root that holds it, as MML_OBSERVE_ARM set the roots: 'copy',
%   'stubs', 'harness', 'matlabroot' or 'session'; 'outside' when no root
%   holds it. SITE is FILE written from its root token ('<copy>/machine/f.m'),
%   followed by ':LINE' when LINE is given. A file outside every root keeps
%   its own path.
%
%   See also MML_OBSERVE_FRAMES, MML_OBSERVE_ARM.

S = observe_state('get');
f = strrep(file, '\', '/');
class = 'outside';
site = f;
for k = 1:numel(S.roots)
    p = S.roots(k).path;
    if strncmp(f, [p '/'], numel(p) + 1)
        class = S.roots(k).class;
        site = [S.roots(k).token f(numel(p) + 1:end)];
        break
    end
end
if nargin > 1 && ~isempty(line)
    site = sprintf('%s:%d', site, line);
end
end
