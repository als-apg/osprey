function pending = stubs_pending(pending, sites)
%STUBS_PENDING The pending entries whose frame the stack SITES still holds.
%
%   An entry pending at depth D (counted from the bottom of the stack) is
%   kept when SITES has at least D frames and the frame D from the bottom
%   is in the entry's file; otherwise its frame has returned.

height = numel(sites);
keep = false(1, numel(pending));
for k = 1:numel(pending)
    d = pending(k).depth;
    keep(k) = d <= height && strcmp(stubs_file(sites{height - d + 1}), pending(k).file);
end
pending = pending(keep);
end
