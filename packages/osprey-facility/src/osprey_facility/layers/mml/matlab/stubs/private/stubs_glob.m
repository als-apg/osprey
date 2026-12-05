function pattern = stubs_glob(glob)
%STUBS_GLOB The regular expression of a channel-name glob, anchored.
%
%   PATTERN = STUBS_GLOB(GLOB) translates a glob as Python's fnmatchcase
%   reads it: * any text, ? one character, [seq] one character of seq,
%   [!seq] one character not in seq; every other character stands for
%   itself, and case counts.

pattern = '^';
i = 1;
n = numel(glob);
while i <= n
    c = glob(i);
    if c == '*'
        pattern = [pattern '.*']; %#ok<AGROW>
    elseif c == '?'
        pattern = [pattern '.']; %#ok<AGROW>
    elseif c == '['
        j = i + 1;
        if j <= n && glob(j) == '!'
            j = j + 1;
        end
        if j <= n && glob(j) == ']'
            j = j + 1;
        end
        while j <= n && glob(j) ~= ']'
            j = j + 1;
        end
        if j > n
            pattern = [pattern '\[']; %#ok<AGROW>
        else
            body = glob(i + 1:j - 1);
            negate = '';
            if ~isempty(body) && body(1) == '!'
                negate = '^';
                body = body(2:end);
            end
            body = strrep(body, '\', '\\');
            if ~isempty(body) && body(1) == '^'
                body = ['\' body];
            end
            pattern = [pattern '[' negate body ']']; %#ok<AGROW>
            i = j;
        end
    else
        pattern = [pattern regexptranslate('escape', c)]; %#ok<AGROW>
    end
    i = i + 1;
end
pattern = [pattern '$'];
end
