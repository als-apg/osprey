function mml_stub_mark(text)
%MML_STUB_MARK Put a unit marker to the marker channel through the link library.
%
%   MML_STUB_MARK(TEXT) puts the text TEXT to the marker channel of the
%   configuration (MML_STUB_ARM, marker), by a put that waits, through the
%   library's own function of the marker's link name. The put is sent as a
%   text. It is no call of the code under observation, so it has no record
%   under calls/; it is written to marks/NNNN.json: text (TEXT), channel,
%   link, site (the source site of the call) and outcome ('pending', then
%   'returned', or 'raised' when the put ended by an error).
%
%   An error of the put passes through untouched. When no marker is
%   configured the call is an error (mml_stub:marker).
%
%   See also MML_STUB_ARM, MML_STUB_RECORD.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
S = stubs_state('get');
if isempty(S.marker.channel) || ~isKey(S.passed, S.marker.link)
    error('mml_stub:marker', 'no unit marker is configured (MML_STUB_ARM, marker)');
end
if ~ischar(text) || size(text, 1) > 1
    error('mml_stub:marker', 'a unit marker is one row of text');
end
pass = S.passed(S.marker.link);
[~, site] = stubs_sites();
rec = struct('text', text, 'channel', S.marker.channel, 'link', S.marker.link, ...
    'site', site, 'outcome', 'pending');
number = stubs_write('marks', rec);
S = stubs_state('get');
S.marking = number;
stubs_state('set', S);
clear restore

watch = onCleanup(@() ended(number, rec, 'raised'));
pass(S.marker.channel, {text});
ended(number, rec, 'returned');
end

function ended(number, rec, outcome)
% Write the outcome of the put, once: the first of the return and the
% clean-up of the marker's frame. The clean-up finds the marker still in
% flight only when the put did not return.
S = stubs_state('get');
if S.marking ~= number
    return
end
quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
S.marking = 0;
stubs_state('set', S);
rec.outcome = outcome;
stubs_write('marks', rec, number);
end
