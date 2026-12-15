function obs_recorder(info)
%OBS_RECORDER The self-test's recorder for record points and generic entries.
%
%   It writes recorder/<n>.json: the breakpoint, the site, the names of the
%   stopped frame's variables, sorted, and the error record MML_OBSERVE_ERROR
%   makes of a writer refusal whose path holds the mask's literal.
d = fullfile(info.out, 'recorder');
if ~isfolder(d)
    mkdir(d);
end
n = numel(dir(fullfile(d, '*.json'))) + 1;
names = sort(fieldnames(info.workspace))';
refusal = MException('mml_record:class', 'class %s at %s is not a class of the typed record', ...
    'matlab.ui.Figure', '.outputs{1}(''zz-observe-fake-71'')');
mml_record_write(fullfile(d, sprintf('%04d.json', n)), struct('breakpoint', info.breakpoint, ...
    'kind', info.kind, 'site', info.site, 'workspace', {names}, ...
    'error', mml_observe_error(refusal)));
end
