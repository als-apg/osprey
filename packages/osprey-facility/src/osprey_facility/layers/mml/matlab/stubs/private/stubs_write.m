function n = stubs_write(kind, rec, n)
%STUBS_WRITE Number one record of the stand-ins and write it under the output.
%
%   N = STUBS_WRITE(KIND, REC) writes REC, a 1x1 struct, to
%   <out>/<KIND>/NNNN.json, numbered per KIND from 1, with the number N as
%   its first field n. KIND is 'writes', 'entries', 'faults', 'prompts',
%   'places', 'defaults', 'calls' or 'marks'. KIND 'stop' writes REC as it is to
%   <out>/stop.json. STUBS_WRITE(KIND, REC, N) writes record N of KIND again
%   (a number already given out), in place of what it held. Every
%   text that holds a secret of the mask table is replaced by the
%   credential marker first (STUBS_MASK), and a value the record
%   cannot hold by a struct naming its class (STUBS_RECORDABLE). The record
%   is searched once more and refused (mml_stub:credential) when a form of
%   a secret is left, as in a field name; no file is written then.

S = stubs_state('get');
numbered = ~strcmp(kind, 'stop');
again = nargin >= 3;
if ~again
    n = 0;
end
if numbered
    if ~again
        n = S.counts.(kind) + 1;
    elseif n < 1 || n > S.counts.(kind)
        error('mml_stub:state', 'record %d of %s was never written', n, kind);
    end
    rec = cell2struct([{n}; struct2cell(rec)], [{'n'}; fieldnames(rec)], 1);
end
rec = stubs_recordable(stubs_mask(rec, S.mask));
text = mml_record_dumps(rec);
site = stubs_site(text, S.mask);
if ~isempty(site)
    error('mml_stub:credential', ['a form of the secret of site %s is left in a ', ...
        '%s record after masking'], site, kind);
end
if numbered
    folder = fullfile(S.out, kind);
    path = fullfile(folder, sprintf('%04d.json', n));
else
    folder = S.out;
    path = fullfile(folder, 'stop.json');
end
if ~isfolder(folder)
    mkdir(folder);
end
% A record written again goes through a sibling file and a rename, so a
% session stopped in the middle of the write still holds the record whole.
final = path;
if again
    path = [final '.part'];
end
[fid, message] = fopen(path, 'w');
if fid < 0
    error('mml_stub:io', 'cannot write the record %s: %s', path, message);
end
fwrite(fid, uint8(text), 'uint8');
fclose(fid);
if again
    [ok, message] = movefile(path, final, 'f');
    if ~ok
        error('mml_stub:io', 'cannot write the record %s: %s', final, message);
    end
end
if numbered && ~again
    S.counts.(kind) = n;
    stubs_state('set', S);
end
end
