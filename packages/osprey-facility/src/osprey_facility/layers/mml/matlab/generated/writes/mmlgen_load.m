function mmlgen_load()
%MMLGEN_LOAD The load statement of a start-up: install the generated part A.
%
%   MMLGEN_LOAD installs the generated configuration of the folder that the
%   environment variable MMLGEN_CONFIG names, with the loader that folder
%   holds (MML_GENERATED_LOAD: the AO with setao, the AD with setad, every
%   other part as the global of its name). The folder is on the path only
%   for the call.
%
%   Call marker: when the environment variable MMLGEN_SITE_LOG names a
%   file, each call appends the line '#config,<caller>:<line>' to it, the
%   caller being the function that holds the load statement. So a run shows
%   how often the statement ran, and where.
%
%   Errors: mmlgen:config when MMLGEN_CONFIG names no folder with a loader.
%
%   See also MMLGEN_VALUE, MML_GENERATED_PATH.

folder = getenv('MMLGEN_CONFIG');
if isempty(folder) || ~exist(fullfile(folder, 'mml_generated_load.m'), 'file')
    error('mmlgen:config', 'MMLGEN_CONFIG names no folder with mml_generated_load.m');
end
stack = dbstack;
where = 'base:0';
if numel(stack) >= 2
    where = sprintf('%s:%d', stack(2).name, stack(2).line);
end
log = getenv('MMLGEN_SITE_LOG');
if ~isempty(log)
    [fid, message] = fopen(log, 'a');
    if fid < 0
        error('mmlgen:log', 'cannot append to the site-read log %s: %s', log, message);
    end
    fprintf(fid, '#config,%s\n', where);
    fclose(fid);
end
addpath(folder);
restore = onCleanup(@() rmpath(folder));
mml_generated_load(folder);
end
