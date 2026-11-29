function obs_recorder(info)
%OBS_RECORDER The self-test's recorder for record points and generic entries.
%
%   It writes recorder/<n>.json: the breakpoint, the site and the names of
%   the stopped frame's variables, sorted.
d = fullfile(info.out, 'recorder');
if ~isfolder(d)
    mkdir(d);
end
n = numel(dir(fullfile(d, '*.json'))) + 1;
names = sort(fieldnames(info.workspace))';
mml_record_write(fullfile(d, sprintf('%04d.json', n)), struct('breakpoint', info.breakpoint, ...
    'kind', info.kind, 'site', info.site, 'workspace', {names}));
end
