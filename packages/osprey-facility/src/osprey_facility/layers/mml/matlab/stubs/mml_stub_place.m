function mml_stub_place(~)
%MML_STUB_PLACE Put the stand-ins first on the path again and check each name.
%
%   MML_STUB_PLACE() puts the stand-in folder first on the path (and this
%   layer's folder on it, when a path-setting step removed it). Then each
%   stubbed name must resolve to its stand-in, and MML_STUB_LINK and
%   MML_STUB_PROMPT to this layer, as WHICH sees them from here. For a
%   recorded name, every further file of that name on the path must lie in
%   the library folder: the recorder stands in front of the library's own
%   function and of nothing else. The check
%   is written to places/NNNN.json: site (the source site of the call),
%   names (how many names were checked) and shadowed (one {name, resolved}
%   per name that does not resolve to its stand-in, or per file behind a
%   recorder that lies outside the library folder; resolved is the file
%   WHICH names, by root token). A shadowed name stops the session
%   (stop.json with status 'shadowed', exit status 8).
%
%   Call it after every path-setting step of the entry. MML_STUB_PLACE(INFO)
%   takes a hit's struct and ignores it, so it serves as the recorder of a
%   record point set on the line after a path-setting step.
%
%   What WHICH cannot see from here is not checked: a variable, a local
%   function or a private folder of the calling file.
%
%   See also MML_STUB_ARM.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
S = stubs_state('get');
if isempty(S.config)
    error('mml_stub:unarmed', 'the stand-ins are not armed (MML_STUB_ARM)');
end
if ~any(strcmp(strsplit(path, pathsep), S.own))
    addpath(S.own, '-end');
end
addpath(S.folder, '-begin');
expected = [cellfun(@(n) {n, [S.folder '/' n '.m']}, keys(S.link), 'UniformOutput', false), ...
    cellfun(@(n) {n, [S.folder '/' n '.m']}, keys(S.prompt), 'UniformOutput', false), ...
    {{'mml_stub_link', [S.own '/mml_stub_link.m']}, {'mml_stub_prompt', [S.own '/mml_stub_prompt.m']}, ...
    {'mml_stub_record', [S.own '/mml_stub_record.m']}}];
shadowed = cell(1, 0);
for k = 1:numel(expected)
    name = expected{k}{1};
    found = which(name);
    if ~same(found, expected{k}{2})
        shadowed{end + 1} = struct('name', name, 'resolved', tokened(found)); %#ok<AGROW>
    end
end
recorded = keys(S.passed);
for k = 1:numel(recorded)
    behind = which(recorded{k}, '-all');
    for j = 2:numel(behind)
        if ~same(fileparts(behind{j}), S.library)
            shadowed{end + 1} = struct('name', recorded{k}, 'resolved', tokened(behind{j})); %#ok<AGROW>
        end
    end
end
[~, site] = stubs_sites();
stubs_write('places', struct('site', site, 'names', numel(expected), 'shadowed', {shadowed}));
if ~isempty(shadowed)
    stubs_stop('shadowed', struct('site', site, 'shadowed', {shadowed}));
end
end

function yes = same(found, expected)
% Whether WHICH's answer is the expected file, links resolved.
found = strrep(found, '\', '/');
yes = strcmp(found, expected);
if ~yes && ~isempty(found) && (isfile(found) || isfolder(found)) && usejava('jvm')
    canonical = @(p) char(java.io.File(p).getCanonicalPath());
    yes = strcmp(canonical(found), canonical(expected));
end
end

function text = tokened(found)
% WHICH's answer with its root written as a token.
if isempty(found)
    text = '';
elseif isfile(found)
    [~, text] = mml_observe_where(found);
else
    text = strrep(strrep(found, '\', '/'), strrep(matlabroot, '\', '/'), '<matlabroot>');
end
end
