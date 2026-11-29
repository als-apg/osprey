function mml_observe_arm(config)
%MML_OBSERVE_ARM Check the breakpoints and start the observer's session.
%
%   MML_OBSERVE_ARM(CONFIG) is the driver's line after the breakpoints. CONFIG
%   is a JSON text (or the struct it decodes to) with the fields:
%
%     copy         the copy root (class 'copy', token <copy>)
%     harness      the harness root (class 'harness', token <harness>)
%     stubs        the stub folders (class 'stubs'), a list
%     out          the output folder; ${NAME} is replaced by the environment
%                  variable NAME
%     mask         the mask table (JSON object site -> literal), or ''
%     exit         true: MATLAB exits when the session ends
%     breakpoints  one element per breakpoint the driver set: id, kind
%                  ('fallback', 'record_point' or 'generic_entry'), file
%                  (absolute), line (0: the file's first executable line) and
%                  recorder (the function a record point or generic entry
%                  calls; '' for none)
%
%   It checks with DBSTATUS that 'caught error' is armed and that every
%   breakpoint is armed at its file and line. On any mismatch it writes
%   end.json with status 'refused' and the reason, and the session ends
%   (exit status 6). The MATLAB root and the session folder ($MML_SESSION)
%   are roots too, with tokens <matlabroot> and <session>.
%
%   See also MML_OBSERVE_ENTRY, MML_OBSERVE_HIT.

st = dbstatus('-completenames');
dbclear('if', 'caught error');
if ischar(config)
    config = jsondecode(config);
end
S = observe_state('get');
S.config = config;
S.out = expand(config.out);
if ~isfolder(fullfile(S.out, 'hits'))
    mkdir(fullfile(S.out, 'hits'));
end
S.roots = roots_of(config);
S.mask = mask_table(config.mask);
S.hits = 0;
remove(S.armed, keys(S.armed));
remove(S.fired, keys(S.fired));
remove(S.ranges, keys(S.ranges));
observe_state('set', S);

problems = {};
if ~any(strcmp({st.cond}, 'caught error'))
    problems{end + 1} = 'caught error is not armed';
end
bps = config.breakpoints;
if isempty(bps)
    bps = struct('id', {}, 'kind', {}, 'file', {}, 'line', {}, 'recorder', {});
end
for k = 1:numel(bps)
    bp = bps(k);
    lines = [];
    for j = 1:numel(st)
        if strcmp(st(j).file, bp.file)
            lines = [lines, st(j).line(:)']; %#ok<AGROW>
        end
    end
    if bp.line == 0 && ~isempty(lines)
        bp.line = min(lines);
    end
    if bp.line == 0 || ~ismember(bp.line, lines)
        problems{end + 1} = sprintf('%s is not armed', bp.id); %#ok<AGROW>
        continue
    end
    S.armed(sprintf('%s:%d', bp.file, bp.line)) = bp;
    S.fired(bp.id) = 0;
end
if ~isempty(problems)
    observe_write('end.json', struct('status', 'refused', ...
        'reason', {problems}, 'matlab', version()));
    if config.exit
        exit(6);
    end
    error('mml_observe:refused', '%s', strjoin(problems, '; '));
end
dbstop('if', 'caught error');
end

function out = expand(out)
names = regexp(out, '\$\{(\w+)\}', 'tokens');
for k = 1:numel(names)
    out = strrep(out, ['${' names{k}{1} '}'], getenv(names{k}{1}));
end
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

function m = mask_table(path)
m = cell(0, 2);
if isempty(path)
    return
end
text = fileread(path);
pairs = regexp(text, '"((?:[^"\\]|\\.)*)"\s*:\s*"((?:[^"\\]|\\.)*)"', 'tokens');
for k = 1:numel(pairs)
    site = jsondecode(['"' pairs{k}{1} '"']);
    literal = jsondecode(['"' pairs{k}{2} '"']);
    if ~isempty(literal)
        m(end + 1, :) = {site, literal}; %#ok<AGROW>
    end
end
[~, order] = sort(m(:, 1));
m = m(order, :);
end
