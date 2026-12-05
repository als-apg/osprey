function mml_stub_readings(list)
%MML_STUB_READINGS Replace the reading table of the armed stand-ins.
%
%   MML_STUB_READINGS(LIST) makes LIST the reading table: a list of
%   {channel, value}, as the readings of MML_STUB_ARM's configuration, given
%   as a JSON text or as what it decodes to. The table that was in force is
%   dropped whole: a channel LIST does not name has no reading any more.
%
%   MML_STUB_READINGS() and MML_STUB_READINGS with an empty LIST ('', [], {}
%   or '[]') put back the readings the stand-ins were armed with.
%
%   Nothing else of the stand-ins' state changes: the numbering of the
%   output folders goes on, the records written stay, a channel written
%   keeps its read-back (which a read returns before any reading), and the
%   prompt answers, the monitor partners and the counts of defaulted reads
%   are as they were. No record is written. So one step of a session can
%   run under readings of its own, between two counts of the records:
%
%       mml_stub_readings(list);   % the step's readings
%       ...                        % the step
%       mml_stub_readings();       % the armed readings again
%
%   The stand-ins must be armed (mml_stub:unarmed otherwise). A LIST that is
%   no list of {channel, value} is an error (mml_stub:config) and leaves
%   the table as it was.
%
%   See also MML_STUB_ARM, MML_STUB_LINK.

quiet = stubs_quiet();
restore = onCleanup(@() stubs_quiet(quiet));
if nargin < 1
    list = [];
end
if ischar(list)
    if isempty(strtrim(list))
        list = [];
    else
        list = jsondecode(list);
    end
end
S = stubs_state('get');
if isempty(S.config)
    error('mml_stub:unarmed', 'the stand-ins are not armed (MML_STUB_ARM)');
end
if isempty(list)
    list = [];
    if isfield(S.config, 'readings')
        list = S.config.readings;
    end
end
S.readings = stubs_readings(list);
stubs_state('set', S);
end
