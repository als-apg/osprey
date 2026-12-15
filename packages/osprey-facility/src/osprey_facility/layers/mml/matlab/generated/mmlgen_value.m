function value = mmlgen_value(stem, site)
%MMLGEN_VALUE The generated value of one read site of a stage file.
%
%   VALUE = MMLGEN_VALUE(STEM, SITE) is the field SITE of the stage file
%   mmlgen_<STEM>.mat, found on the path (MML_GENERATED_PATH puts its
%   folder there). Statement form, MMLGEN_VALUE STEM SITE, returns it as
%   ans. It works in scripts, local functions and functions alike.
%
%   Each stage file is loaded once per session: the loaded struct is kept
%   per stem in a persistent cache. CLEAR FUNCTIONS (or clear mmlgen_value)
%   empties the cache, and the next read loads the file again.
%
%   Site-read log: when the environment variable MMLGEN_SITE_LOG names a
%   file, every read appends the line '<stem>,<site>' and every load of a
%   stage file the line '#load,<stem>'. A proof run pulls the log, so each
%   read is attributed to the call that made it (the caller writes its own
%   call markers into the same file). Without the variable nothing is
%   logged.
%
%   Errors: mmlgen:file when no stage file of STEM is on the path;
%   mmlgen:site when the stage file has no field SITE.
%
%   See also MML_GENERATED_PATH, MML_GENERATED_INSTALL.

persistent cache
if isempty(cache)
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
end
stem = char(stem);
site = char(site);
if ~isKey(cache, stem)
    file = which(['mmlgen_' stem '.mat']);
    if isempty(file)
        error('mmlgen:file', 'no stage file mmlgen_%s.mat on the path', stem);
    end
    cache(stem) = load(file);
    log_line(['#load,' stem]);
end
table = cache(stem);
if ~isfield(table, site)
    error('mmlgen:site', 'the stage file mmlgen_%s.mat has no site %s', stem, site);
end
value = table.(site);
log_line([stem ',' site]);
end

function log_line(line)
% Append LINE to the site-read log, when the session names one.
path = getenv('MMLGEN_SITE_LOG');
if isempty(path)
    return
end
[fid, message] = fopen(path, 'a');
if fid < 0
    error('mmlgen:log', 'cannot append to the site-read log %s: %s', path, message);
end
fprintf(fid, '%s\n', line);
fclose(fid);
end
