function rec = mml_observe_error(err)
%MML_OBSERVE_ERROR The record of an error: identifier, message, class and path.
%
%   REC = MML_OBSERVE_ERROR(ERR) returns a 1x1 struct with the char rows
%   identifier (ERR.identifier), message (ERR.message, masked in place by
%   MML_OBSERVE_MASK), class and path. For the record writer's refusal
%   (mml_record:class) class and path are the class of the value the record
%   cannot hold and its path in the record (MML_RECORD_REFUSAL), masked in
%   place as well; for any other error they are empty.
%
%   See also MML_OBSERVE_MASK, MML_RECORD_REFUSAL.

refusal = mml_record_refusal(err);
rec = struct('identifier', err.identifier, 'message', mml_observe_mask(err.message), ...
    'class', mml_observe_mask(refusal.class), 'path', mml_observe_mask(refusal.path));
end
