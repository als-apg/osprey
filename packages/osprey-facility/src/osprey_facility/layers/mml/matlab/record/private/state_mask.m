function [y, hit] = state_mask(x, table)
%STATE_MASK X with every text that holds a secret replaced by the marker.
%
%   HIT says whether anything was replaced. X is never changed in place: a
%   containers.Map, a handle class, is rebuilt when one of its values is
%   masked.

y = x;
hit = false;
if isempty(table.sites)
    return
end
if isa(x, 'mml_record_credential')
    return
end
switch class(x)
    case 'char'
        site = char_site(x, table);
        if ~isempty(site)
            y = mml_record_credential(site);
            hit = true;
        end
    case 'string'
        for i = 1:numel(x)
            if ~ismissing(x(i))
                site = state_site(char(x(i)), table);
                if ~isempty(site)
                    y = mml_record_credential(site);
                    hit = true;
                    return
                end
            end
        end
    case 'struct'
        names = fieldnames(x);
        for e = 1:numel(x)
            for f = 1:numel(names)
                [v, h] = state_mask(x(e).(names{f}), table);
                if h
                    y(e).(names{f}) = v;
                    hit = true;
                end
            end
        end
    case 'cell'
        for e = 1:numel(x)
            [v, h] = state_mask(x{e}, table);
            if h
                y{e} = v;
                hit = true;
            end
        end
    case 'containers.Map'
        [y, hit] = map_mask(x, table);
    case 'function_handle'
        site = state_site(func2str(x), table);
        if isempty(site)
            info = functions(x);
            if isfield(info, 'workspace') && ~isempty(info.workspace)
                [~, h] = state_mask(info.workspace{1}, table);
                if h
                    site = first_site(info.workspace{1}, table);
                end
            end
        end
        if ~isempty(site)
            y = mml_record_credential(site);
            hit = true;
        end
    otherwise
        if isobject(x) && isempty(metaclass(x))
            state = warning('off', 'all');
            s = struct(x);
            warning(state);
            if state_any(s, table)
                y = mml_record_credential(first_site(s, table));
                hit = true;
            end
        end
end
end

function [y, hit] = map_mask(m, table)
y = m;
hit = false;
k = keys(m);
v = values(m);
site = '';
if strcmp(m.KeyType, 'char')
    for i = 1:numel(k)
        site = state_site(k{i}, table);
        if ~isempty(site)
            break
        end
    end
end
if isempty(site)
    masked = v;
    for i = 1:numel(v)
        [masked{i}, h] = state_mask(v{i}, table);
        hit = hit || h;
    end
    if ~hit
        return
    end
    if strcmp(m.ValueType, 'any')
        y = containers.Map('KeyType', m.KeyType, 'ValueType', 'any');
        for i = 1:numel(k)
            y(k{i}) = masked{i};
        end
        return
    end
    site = first_site(v, table);
end
y = mml_record_credential(site);
hit = true;
end

function yes = state_any(x, table)
[~, yes] = state_mask(x, table);
end

function site = first_site(x, table)
% The site of the first secret found anywhere in X.
[y, ~] = state_mask(x, table);
site = find_marker(y);
end

function site = find_marker(y)
site = '';
if isa(y, 'mml_record_credential')
    site = y.Site;
elseif isstruct(y)
    names = fieldnames(y);
    for e = 1:numel(y)
        for f = 1:numel(names)
            site = find_marker(y(e).(names{f}));
            if ~isempty(site)
                return
            end
        end
    end
elseif iscell(y)
    for e = 1:numel(y)
        site = find_marker(y{e});
        if ~isempty(site)
            return
        end
    end
elseif isa(y, 'containers.Map')
    site = find_marker(values(y));
end
end

function site = char_site(x, table)
site = '';
if ndims(x) > 2
    x = reshape(x, size(x, 1), []);
end
if size(x, 1) <= 1
    site = state_site(x, table);
    return
end
for r = 1:size(x, 1)
    site = state_site(x(r, :), table);
    if ~isempty(site)
        return
    end
end
site = state_site(reshape(x.', 1, []), table);
end
