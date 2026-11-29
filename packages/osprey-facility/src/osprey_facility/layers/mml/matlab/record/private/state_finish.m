function state_finish(out, value, table)
%STATE_FINISH Mask VALUE, check the record holds no secret, and write it to OUT.
%
%   The record is made in full before OUT is opened, so a refused value
%   (mml_record:class, mml_record:credential) leaves no file.

masked = state_mask(value, table);
text = mml_record_dumps(masked);
site = state_site(text, table);
if ~isempty(site)
    error('mml_record:credential', ['a form of the secret of site %s is left in the ', ...
        'record after masking (a field name, a map key or a value the mask cannot reach)'], site);
end
[fid, message] = fopen(out, 'w');
if fid < 0
    error('mml_record:io', 'cannot write the record %s: %s', out, message);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, uint8(text), 'uint8');
end
