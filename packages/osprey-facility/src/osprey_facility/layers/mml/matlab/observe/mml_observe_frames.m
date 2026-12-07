function frames = mml_observe_frames()
%MML_OBSERVE_FRAMES The stack of the observed program, innermost first.
%
%   FRAMES = MML_OBSERVE_FRAMES() returns a struct array with fields file,
%   name, line, class and site, one element per frame of the caller's stack.
%   The observer's own frames on top of the stack (the hit line's) are left
%   out. CLASS and SITE are as MML_OBSERVE_WHERE gives them.
%
%   See also MML_OBSERVE_WHERE, MML_OBSERVE_HIT.

st = dbstack('-completenames');
me = strrep(fileparts(mfilename('fullpath')), '\', '/');
k = 1;
while k <= numel(st) && strncmp(strrep(st(k).file, '\', '/'), [me '/'], numel(me) + 1)
    k = k + 1;
end
st = st(k:end);
frames = struct('file', {}, 'name', {}, 'line', {}, 'class', {}, 'site', {});
for i = 1:numel(st)
    [c, s] = mml_observe_where(st(i).file, st(i).line);
    frames(end + 1) = struct('file', st(i).file, 'name', st(i).name, ...
        'line', st(i).line, 'class', c, 'site', s); %#ok<AGROW>
end
end
