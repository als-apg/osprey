function stubs_stop(status, rec)
%STUBS_STOP End the session: a stand-in cannot stand in.
%
%   STUBS_STOP(STATUS, REC) writes <out>/stop.json, the struct with the
%   field status (STATUS) followed by the fields of REC, and ends the
%   session. STATUS is 'shadowed' (a stubbed name does not resolve to its
%   stand-in; exit status 8) or 'broken' (a stand-in itself failed; exit
%   status 9). With the configuration's exit set, MATLAB exits; otherwise
%   the error mml_stub:stopped is raised. When the record cannot be written
%   whole, stop.json holds the status and that failure's identifier and
%   message (masked).

S = stubs_state('get');
rec = cell2struct([{status}; struct2cell(rec)], [{'status'}; fieldnames(rec)], 1);
try
    stubs_write('stop', rec);
catch err
    fid = fopen(fullfile(S.out, 'stop.json'), 'w');
    if fid >= 0
        fwrite(fid, uint8(mml_record_dumps(struct('status', status, ...
            'identifier', err.identifier, ...
            'message', stubs_mask(err.message, S.mask)))), 'uint8');
        fclose(fid);
    end
end
codes = struct('shadowed', 8, 'broken', 9);
if isstruct(S.config) && isfield(S.config, 'exit') && isequal(S.config.exit, true)
    exit(codes.(status));
end
error('mml_stub:stopped', 'the stand-ins stopped the session: %s', status);
end
