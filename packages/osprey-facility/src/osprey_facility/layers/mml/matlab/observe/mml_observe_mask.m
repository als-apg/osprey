function value = mml_observe_mask(text)
%MML_OBSERVE_MASK Mask a text that holds a credential literal.
%
%   VALUE = MML_OBSERVE_MASK(TEXT) returns MML_RECORD_CREDENTIAL(SITE) when
%   TEXT holds the literal of a site of the mask table (sites in sorted
%   order, the first that matches), and TEXT itself otherwise.
%
%   See also MML_OBSERVE_ARM, MML_RECORD_CREDENTIAL.

S = observe_state('get');
value = text;
for k = 1:size(S.mask, 1)
    if contains(text, S.mask{k, 2})
        value = mml_record_credential(S.mask{k, 1});
        return
    end
end
end
