function table = state_mask_table(path)
%STATE_MASK_TABLE Read the mask table: a JSON object site id -> secret.
%
%   TABLE has the fields sites and secrets (cell rows, sites in sorted
%   order) and forms: per site, the texts that betray the secret inside
%   base64 (state_site). The object is read key by key, so site ids that
%   are no MATLAB field names keep their spelling.

if ~ischar(path) || isempty(path)
    error('mml_record:mask', 'the mask table path must be a non-empty char row');
end
[fid, message] = fopen(path, 'r');
if fid < 0
    error('mml_record:mask', 'cannot read the mask table %s: %s', path, message);
end
text = native2unicode(fread(fid, inf, '*uint8').', 'UTF-8');
fclose(fid);
body = strtrim(text);
if isempty(body) || body(1) ~= '{' || body(end) ~= '}'
    error('mml_record:mask', 'the mask table %s is not a JSON object', path);
end
string_ = '"((?:[^"\\]|\\.)*)"';
pairs = regexp(body, [string_, '\s*:\s*', string_], 'tokens');
rest = regexprep(body(2:end - 1), [string_, '\s*:\s*', string_], '');
if ~isempty(regexprep(rest, '[\s,]', ''))
    error('mml_record:mask', 'the mask table %s holds a value that is not a string', path);
end
sites = cell(1, numel(pairs));
secrets = cell(1, numel(pairs));
for i = 1:numel(pairs)
    sites{i} = jsondecode(['"', pairs{i}{1}, '"']);
    secrets{i} = jsondecode(['"', pairs{i}{2}, '"']);
    if isempty(sites{i}) || isempty(secrets{i})
        error('mml_record:mask', 'the mask table %s has an empty site or secret', path);
    end
end
[sites, order] = sort(sites);
secrets = secrets(order);
forms = cell(1, numel(secrets));
for i = 1:numel(secrets)
    forms{i} = base64_forms(secrets{i});
end
table = struct('sites', {sites}, 'secrets', {secrets}, 'forms', {forms});
end

function forms = base64_forms(secret)
% The base64 text of the secret's bytes at each of the three offsets, cut to
% the groups that hold only secret bytes, in both alphabets.
bytes = unicode2native(secret, 'UTF-8');
forms = {};
for k = 0:2
    b = [zeros(1, k, 'uint8'), bytes];
    encoded = matlab.net.base64encode(b);
    first = ceil(k / 3);
    last = floor(numel(b) / 3) - 1;
    if last < first
        continue
    end
    core = encoded(4 * first + 1:4 * (last + 1));
    if numel(core) >= 8
        forms{end + 1} = core; %#ok<AGROW>
        forms{end + 1} = strrep(strrep(core, '+', '-'), '/', '_'); %#ok<AGROW>
    end
end
forms = unique(forms, 'stable');
end
