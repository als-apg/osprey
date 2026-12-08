function value = mml_observe_mask(text)
%MML_OBSERVE_MASK Mask the credential literals a text holds, in place.
%
%   VALUE = MML_OBSERVE_MASK(TEXT) returns TEXT with each literal of a site
%   of the mask table replaced where it stands by '<credential:SITE>'
%   (sites in sorted order). The rest of TEXT is kept, so an error message
%   keeps the class and the path it names. A TEXT that is not a char row is
%   returned as it is.
%
%   See also MML_OBSERVE_ERROR, MML_OBSERVE_ARM.

value = text;
if ~ischar(value) || size(value, 1) > 1
    return
end
S = observe_state('get');
for k = 1:size(S.mask, 1)
    value = strrep(value, S.mask{k, 2}, ['<credential:', S.mask{k, 1}, '>']);
end
end
