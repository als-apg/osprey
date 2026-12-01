function mml_stub_arm(config)
%MML_STUB_ARM Write the stand-ins, put them first on the path and check them.
%
%   MML_STUB_ARM(CONFIG) starts the stand-ins of a recorded session. It runs
%   inside the session's entry, after MML_OBSERVE_ARM, before the code under
%   observation. CONFIG is a JSON text, the path of a JSON file, or the
%   struct either decodes to. Every name of the facility is in it:
%
%     folder         the stand-in folder: one file per stubbed name is
%                    written there ('${MML_SESSION}/stubs'). It must be one
%                    of the observer's stub folders, so its frames are
%                    classed 'stubs'
%     out            the output folder ('${MML_SESSION}/out/stubs')
%     link           the link entries: a list of {name, kind}. kind 'write'
%                    (a put that waits), 'write_nowait' (a put that does not
%                    wait) or 'read' (a get); any other kind is a stubbed
%                    name whose every call is a fault
%     prompts        the prompt functions: a list of {name, kind}. kind
%                    'buttons' (questdlg), 'fields' (inputdlg), 'list'
%                    (listdlg), 'choice' (menu), 'text' (input) or 'wait'
%                    (uiwait, keyboard); see MML_STUB_PROMPT
%     generic        the generic layer: copy-relative folders, subfolders
%                    included ('mmlt/mml')
%     channel_rules  a list of {channel, site}: a write to a channel that
%                    the glob CHANNEL matches records its value as
%                    MML_RECORD_CREDENTIAL(SITE), whatever the value
%     mask           the mask table (a JSON object site id -> secret), or ''
%     readings       the condition's reading table: a list of {channel, value}
%                    (MML_STUB_READINGS replaces it for a step and puts it
%                    back)
%     default_readings  what a read with no value returns: '' (absent; the
%                    read is a fault, see MML_STUB_LINK) or 'zero' (a double
%                    zero in the caller's shape, logged under defaults/)
%     answers        the condition's prompt answers: a list of {site,
%                    answer}; SITE is the prompt's call site, copy-relative
%                    or with its root token ('mmlt/m/f.m:98' is
%                    '<copy>/mmlt/m/f.m:98'); ANSWER is 'first', 'cancel',
%                    'not-reached' or {value: V}
%     partners       the monitor partners: a list of {read, from}. A read
%                    of a channel of field READ of an AO family returns the
%                    value last written to the channel of field FROM of the
%                    same family and device
%     exit           true: a stop ends MATLAB (exit status 8 shadowed,
%                    9 broken); false: it raises mml_stub:stopped
%
%   ${NAME} in folder, out and mask is replaced by the environment variable
%   NAME. Each stand-in is a function file named after the stubbed name
%   that hands its call to MML_STUB_LINK or MML_STUB_PROMPT. The arm then
%   calls MML_STUB_PLACE, which puts the stand-in folder first on the path
%   and stops the session when a stubbed name does not resolve to its
%   stand-in.
%
%   The output folder receives, each numbered NNNN.json from 1:
%
%     writes/    one record per channel written (MML_STUB_LINK)
%     entries/   one record per generic-entry hit (MML_STUB_ENTRY)
%     faults/    the fault log (MML_STUB_LINK, MML_STUB_PROMPT)
%     prompts/   one record per prompt answered (MML_STUB_PROMPT)
%     places/    one record per placement check (MML_STUB_PLACE)
%     defaults/  one record per channel and source site read by default
%                (MML_STUB_LINK, with default_readings 'zero')
%
%   and stop.json when the stand-ins stopped the session. Every text that
%   holds a secret of the mask table is recorded as the credential marker.
%   The stand-ins keep their state in a locked persistent variable, never
%   in a global or the root object's application data.
%
%   See also MML_STUB_PLACE, MML_STUB_LINK, MML_STUB_PROMPT, MML_STUB_ENTRY,
%   MML_STUB_READINGS, MML_OBSERVE_ARM.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
if ischar(config)
    if isempty(config) || config(1) ~= '{'
        config = fileread(config);
    end
    config = jsondecode(config);
end
S = stubs_state('get');
S.config = config;
S.out = expand(config.out);
S.folder = regexprep(strrep(expand(config.folder), '\', '/'), '/+$', '');
S.own = strrep(fileparts(mfilename('fullpath')), '\', '/');
S.link = kinds(option(config, 'link'), 'link');
S.prompt = kinds(option(config, 'prompts'), 'prompts');
both = intersect(keys(S.link), keys(S.prompt));
if ~isempty(both)
    error('mml_stub:config', 'a name is both a link entry and a prompt: %s', strjoin(both, ', '));
end
generic = texts(option(config, 'generic'));
S.generic = cell(1, numel(generic));
for k = 1:numel(generic)
    S.generic{k} = ['<copy>/' regexprep(strrep(generic{k}, '\', '/'), '^/+|/+$', '') '/'];
end
S.rules = struct('pattern', {}, 'site', {});
for item = items(option(config, 'channel_rules'))
    S.rules(end + 1) = struct('pattern', stubs_glob(item{1}.channel), 'site', item{1}.site);
end
S.mask = stubs_mask_table(expand(char(option(config, 'mask'))));
S.readings = stubs_readings(option(config, 'readings'));
S.defaults = char(option(config, 'default_readings'));
if ~any(strcmp(S.defaults, {'', 'zero'}))
    error('mml_stub:config', 'default_readings is ''zero'' or absent, not %s', S.defaults);
end
S.defaulted = containers.Map('KeyType', 'char', 'ValueType', 'any');
S.defaulted_reads = 0;
S.answers = containers.Map('KeyType', 'char', 'ValueType', 'any');
for item = items(option(config, 'answers'))
    site = item{1}.site;
    if ~startsWith(site, '<')
        site = ['<copy>/' site];
    end
    S.answers(site) = item{1}.answer;
end
S.partners = struct('read', {}, 'from', {});
for item = items(option(config, 'partners'))
    S.partners(end + 1) = struct('read', item{1}.read, 'from', item{1}.from);
end
S.written = containers.Map('KeyType', 'char', 'ValueType', 'any');
S.pending = S.pending([]);
S.counts = structfun(@(x) 0, S.counts, 'UniformOutput', false);
stubs_state('set', S);

if ~isfolder(S.folder)
    mkdir(S.folder);
end
names = keys(S.link);
for k = 1:numel(names)
    standin(S.folder, names{k}, 'mml_stub_link');
end
names = keys(S.prompt);
for k = 1:numel(names)
    standin(S.folder, names{k}, 'mml_stub_prompt');
end
[~, own] = mml_observe_where([S.own '/x']);
[~, folder] = mml_observe_where([S.folder '/x']);
S.stubsites = {own(1:end - 1), folder(1:end - 1)};
stubs_state('set', S);
rehash
mml_stub_place();
end

function standin(folder, name, target)
% Write the function file of one stand-in.
if ~isvarname(name)
    error('mml_stub:config', 'a stubbed name is no function name: %s', name);
end
text = sprintf(['function varargout = %s(varargin)\n', ...
    '%%%s Stand-in written by MML_STUB_ARM; the call goes to %s.\n', ...
    '[varargout{1:nargout}] = %s(''%s'', varargin{:});\n', ...
    'end\n'], name, upper(name), upper(target), target, name);
path = fullfile(folder, [name '.m']);
[fid, message] = fopen(path, 'w');
if fid < 0
    error('mml_stub:io', 'cannot write the stand-in %s: %s', path, message);
end
fwrite(fid, uint8(text), 'uint8');
fclose(fid);
end

function map = kinds(list, what)
% A name -> kind map of a list of {name, kind}.
map = containers.Map('KeyType', 'char', 'ValueType', 'char');
for item = items(list)
    if isKey(map, item{1}.name)
        error('mml_stub:config', 'the %s list names %s twice', what, item{1}.name);
    end
    map(item{1}.name) = item{1}.kind;
end
end

function value = option(config, name)
% A field of the configuration, or [] when it has none.
value = [];
if isfield(config, name)
    value = config.(name);
end
end

function list = items(value)
% The objects of a decoded JSON list, as a cell row of 1x1 structs.
if isempty(value)
    list = cell(1, 0);
elseif isstruct(value)
    list = num2cell(reshape(value, 1, []));
else
    list = reshape(value, 1, []);
end
end

function list = texts(value)
% The texts of a decoded JSON list, as a cell row.
if isempty(value)
    list = cell(1, 0);
elseif ischar(value)
    list = {value};
else
    list = reshape(cellstr(value), 1, []);
end
end

function out = expand(out)
% OUT with ${NAME} replaced by the environment variable NAME.
names = regexp(out, '\$\{(\w+)\}', 'tokens');
for k = 1:numel(names)
    out = strrep(out, ['${' names{k}{1} '}'], getenv(names{k}{1}));
end
end
