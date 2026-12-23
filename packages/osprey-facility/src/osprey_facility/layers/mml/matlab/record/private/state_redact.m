function text = state_redact(text, table)
%STATE_REDACT TEXT with each secret of TABLE replaced in place by its marker text.
%
%   A plain secret (so also user:secret) and a base64 form of it are
%   replaced where they stand by '<credential:SITE>', the rest of TEXT is
%   kept. When a form is left that cannot be cut out in place (URL-encoded),
%   the whole TEXT becomes '<credential:SITE>'. TEXT is a char row; the
%   result is one.

for i = 1:numel(table.sites)
    marker = ['<credential:', table.sites{i}, '>'];
    text = strrep(text, table.secrets{i}, marker);
    for f = 1:numel(table.forms{i})
        text = strrep(text, table.forms{i}{f}, marker);
    end
end
site = state_site(text, table);
if ~isempty(site)
    text = ['<credential:', site, '>'];
end
text = reshape(text, 1, []);
end
