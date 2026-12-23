function site = state_site(text, table)
%STATE_SITE The site whose secret TEXT holds, or '' when none.
%
%   A secret is held plain (so also as user:secret), URL-encoded (TEXT after
%   %XX decoding, with or without + as a space, as Latin-1 bytes and as
%   UTF-8) or in base64 (the forms of state_mask_table). The first site in
%   sorted order wins.

site = '';
if isempty(text) || isempty(table.sites)
    return
end
decoded = {};
if any(text == '%') || any(text == '+')
    for plus = [false, true]
        t = text;
        if plus
            t = strrep(t, '+', ' ');
        end
        latin = regexprep(t, '%([0-9A-Fa-f]{2})', '${char(hex2dec($1))}');
        decoded{end + 1} = latin; %#ok<AGROW>
        if any(latin > 127) && all(latin < 256)
            decoded{end + 1} = native2unicode(uint8(latin), 'UTF-8'); %#ok<AGROW>
        end
    end
end
for i = 1:numel(table.sites)
    secret = table.secrets{i};
    hit = contains(text, secret) || any(contains(decoded, secret)) ...
        || (~isempty(table.forms{i}) && any(contains(text, table.forms{i})));
    if hit
        site = table.sites{i};
        return
    end
end
end
