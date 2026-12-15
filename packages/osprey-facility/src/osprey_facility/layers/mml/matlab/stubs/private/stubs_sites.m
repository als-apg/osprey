function [sites, source] = stubs_sites(sites)
%STUBS_SITES A stack's sites without the stand-ins' own frames, and its source site.
%
%   [SITES, SOURCE] = STUBS_SITES(SITES) takes the sites of a stack,
%   innermost first, as MML_OBSERVE_FRAMES writes them ('<copy>/m/f.m:12').
%   With no argument it takes the caller's stack. The leading frames of this
%   layer and of the stand-in folder are dropped from SITES. SOURCE is the
%   innermost site outside the MATLAB root, the harness, the stubs (this
%   layer and the stand-in folder) and the generic layer (the copy-relative
%   folders the configuration names, subfolders included); '' when every
%   frame is one of those.

S = stubs_state('get');
if nargin == 0
    frames = mml_observe_frames();
    sites = {frames.site};
end
skip = [S.stubsites, {'<matlabroot>/', '<harness>/'}];
k = 1;
while k <= numel(sites) && starts(sites{k}, S.stubsites)
    k = k + 1;
end
sites = reshape(sites(k:end), 1, []);
source = '';
for i = 1:numel(sites)
    if ~starts(sites{i}, skip) && ~starts(sites{i}, S.generic)
        source = sites{i};
        return
    end
end
end

function yes = starts(site, prefixes)
yes = false;
for j = 1:numel(prefixes)
    if strncmp(site, prefixes{j}, numel(prefixes{j}))
        yes = true;
        return
    end
end
end
