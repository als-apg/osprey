function y = stubs_mask(x, table)
%STUBS_MASK X with every text that holds a secret replaced by the marker.
%
%   A char (any row, or the rows joined), a string element or a function
%   handle's text that holds a secret of TABLE (STUBS_SITE) becomes
%   MML_RECORD_CREDENTIAL(site) whole. Struct fields and cell elements are
%   masked in place. A containers.Map that holds a secret in a key or value
%   becomes the marker whole. Other values are returned as they are.

y = x;
if isempty(table.sites) || isa(x, 'mml_record_credential')
    return
end
switch class(x)
    case 'char'
        site = char_site(x, table);
        if ~isempty(site)
            y = mml_record_credential(site);
        end
    case 'string'
        for i = 1:numel(x)
            if ~ismissing(x(i))
                site = stubs_site(char(x(i)), table);
                if ~isempty(site)
                    y = mml_record_credential(site);
                    return
                end
            end
        end
    case 'struct'
        names = fieldnames(x);
        for e = 1:numel(x)
            for f = 1:numel(names)
                y(e).(names{f}) = stubs_mask(x(e).(names{f}), table);
            end
        end
    case 'cell'
        for e = 1:numel(x)
            y{e} = stubs_mask(x{e}, table);
        end
    case 'containers.Map'
        site = '';
        k = keys(x);
        v = values(x);
        for i = 1:numel(k)
            if ischar(k{i})
                site = stubs_site(k{i}, table);
            end
            if isempty(site)
                site = first_site(v{i}, table);
            end
            if ~isempty(site)
                y = mml_record_credential(site);
                return
            end
        end
    case 'function_handle'
        site = stubs_site(func2str(x), table);
        if ~isempty(site)
            y = mml_record_credential(site);
        end
end
end

function site = first_site(x, table)
% The site of the first secret found anywhere in X, or ''.
site = '';
y = stubs_mask(x, table);
if isa(y, 'mml_record_credential')
    site = y.Site;
elseif isstruct(y) || iscell(y)
    if isstruct(y)
        items = struct2cell(y(:));
    else
        items = y(:);
    end
    for i = 1:numel(items)
        if isa(items{i}, 'mml_record_credential')
            site = items{i}.Site;
            return
        end
        site = first_site(items{i}, table);
        if ~isempty(site)
            return
        end
    end
end
end

function site = char_site(x, table)
site = '';
if ndims(x) > 2
    x = reshape(x, size(x, 1), []);
end
if size(x, 1) <= 1
    site = stubs_site(x, table);
    return
end
for r = 1:size(x, 1)
    site = stubs_site(x(r, :), table);
    if ~isempty(site)
        return
    end
end
site = stubs_site(reshape(x.', 1, []), table);
end
