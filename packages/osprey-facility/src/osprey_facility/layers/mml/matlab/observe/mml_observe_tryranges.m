function [ranges, ok] = mml_observe_tryranges(file)
%MML_OBSERVE_TRYRANGES The try blocks of a MATLAB file, by line.
%
%   [RANGES, OK] = MML_OBSERVE_TRYRANGES(FILE) reads the .m file FILE and
%   returns one row [TRY LAST] per try statement: TRY is the line of the
%   keyword try, LAST the last line of its body (the line before its catch,
%   or before its end when it has no catch). A try and its catch on one line
%   give LAST = TRY. OK is false, and RANGES empty, when FILE is no readable
%   .m file, has a .p file beside it, or its blocks do not balance.
%
%   The scan skips comments (line and block), strings, continuations and
%   everything inside brackets, so an end that indexes is never a keyword.
%   Whether function counts as a block opener is decided by the file: it
%   does when the ends balance with it, not otherwise.
%
%   See also MML_OBSERVE_HIT.

ranges = zeros(0, 2);
ok = false;
[~, ~, ext] = fileparts(file);
if ~strcmp(ext, '.m') || ~isfile(file) || isfile([file(1:end - 2) '.p'])
    return
end
[fid, ~] = fopen(file, 'r');
if fid < 0
    return
end
text = fread(fid, Inf, '*char')';
fclose(fid);
lines = regexp(text, '\r?\n', 'split');

hard = {'if', 'for', 'parfor', 'while', 'switch', 'try', 'spmd'};
soft = {'properties', 'methods', 'events', 'enumeration', 'arguments'};
words = {};      % keyword events: word
at = [];         % and its line
isclassdef = false;
depth = 0;
comment = 0;     % block comment nesting
for n = 1:numel(lines)
    s = lines{n};
    t = strtrim(s);
    if strcmp(t, '%{') || strcmp(t, '...{')
        comment = comment + 1;
        continue
    end
    if comment > 0
        if strcmp(t, '%}')
            comment = comment - 1;
        end
        continue
    end
    if ~isempty(t) && t(1) == '!'
        continue
    end
    first = true;
    i = 1;
    m = numel(s);
    while i <= m
        c = s(i);
        if c == '%'
            break
        elseif c == '.' && i + 2 <= m && s(i + 1) == '.' && s(i + 2) == '.'
            break
        elseif c == '"'
            i = skip_string(s, i, '"');
            first = false;
            continue
        elseif c == ''''
            if i > 1 && (is_word(s(i - 1)) || any(s(i - 1) == ')]}.'''))
                i = i + 1;   % transpose
            else
                i = skip_string(s, i, '''');
            end
            first = false;
            continue
        elseif any(c == '([{')
            depth = depth + 1;
        elseif any(c == ')]}')
            depth = max(0, depth - 1);
        elseif (c == ',' || c == ';') && depth == 0
            first = true;
            i = i + 1;
            continue
        elseif is_letter(c)
            j = i;
            while j <= m && is_word(s(j))
                j = j + 1;
            end
            w = s(i:j - 1);
            dotted = i > 1 && s(i - 1) == '.';
            if depth == 0 && ~dotted
                rest = strtrim(s(j:end));
                if any(strcmp(w, hard)) || strcmp(w, 'end') || strcmp(w, 'catch') ...
                        || (strcmp(w, 'function') && first)
                    words{end + 1} = w; %#ok<AGROW>
                    at(end + 1) = n; %#ok<AGROW>
                elseif strcmp(w, 'classdef') && first
                    isclassdef = true;
                    words{end + 1} = w; %#ok<AGROW>
                    at(end + 1) = n; %#ok<AGROW>
                elseif any(strcmp(w, soft)) && first && is_block_line(rest) ...
                        && (isclassdef || strcmp(w, 'arguments'))
                    words{end + 1} = w; %#ok<AGROW>
                    at(end + 1) = n; %#ok<AGROW>
                end
            end
            first = false;
            i = j;
            continue
        elseif c >= '0' && c <= '9'
            j = i;
            while j <= m && (is_word(s(j)) || (s(j) == '.' && ~(j + 1 <= m && s(j + 1) == '.')))
                j = j + 1;
            end
            first = false;
            i = j;
            continue
        elseif c ~= ' ' && c ~= sprintf('\t')
            first = false;
        end
        i = i + 1;
    end
end

openers = [hard, soft, {'classdef'}];
nopen = sum(ismember(words, openers));
nend = sum(strcmp(words, 'end'));
nfun = sum(strcmp(words, 'function'));
if nend == nopen + nfun
    openers{end + 1} = 'function';
elseif nend ~= nopen
    return
end

stack = struct('word', {}, 'line', {}, 'catch', {});
for k = 1:numel(words)
    w = words{k};
    if any(strcmp(w, openers))
        stack(end + 1) = struct('word', w, 'line', at(k), 'catch', 0); %#ok<AGROW>
    elseif strcmp(w, 'catch')
        if isempty(stack) || ~strcmp(stack(end).word, 'try')
            return
        end
        if stack(end).catch == 0
            stack(end).catch = at(k);
        end
    elseif strcmp(w, 'end')
        if isempty(stack)
            return
        end
        top = stack(end);
        stack(end) = [];
        if strcmp(top.word, 'try')
            stop = top.catch;
            if stop == 0
                stop = at(k);
            end
            ranges(end + 1, :) = [top.line, max(top.line, stop - 1)]; %#ok<AGROW>
        end
    end
end
if ~isempty(stack)
    ranges = zeros(0, 2);
    return
end
ranges = sortrows(ranges);
ok = true;
end

function i = skip_string(s, i, q)
% The index after the string that opens at s(i).
m = numel(s);
i = i + 1;
while i <= m
    if s(i) == q
        if i + 1 <= m && s(i + 1) == q
            i = i + 2;
            continue
        end
        i = i + 1;
        return
    end
    i = i + 1;
end
end

function tf = is_letter(c)
tf = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
end

function tf = is_word(c)
tf = is_letter(c) || (c >= '0' && c <= '9') || c == '_';
end

function tf = is_block_line(rest)
% A block keyword stands alone on its statement or takes attributes in ().
tf = isempty(rest) || rest(1) == '%' || rest(1) == '(' && ~contains(rest, '=') ...
    || rest(1) == ',' || rest(1) == ';';
end
