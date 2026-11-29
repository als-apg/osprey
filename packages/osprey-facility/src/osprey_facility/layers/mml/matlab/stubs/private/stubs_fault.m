function stubs_fault(kind, name, detail, message)
%STUBS_FAULT Write one entry of the fault log.
%
%   STUBS_FAULT(KIND, NAME, DETAIL, MESSAGE) writes faults/NNNN.json: kind
%   ('read', 'prompt' or 'link'), name (the stubbed name called), detail
%   (the channel, or the prompt's call site), site (the source site of the
%   call), stack (the caller's stack without the stand-ins' frames) and
%   message. The caller raises the error afterwards.

[sites, source] = stubs_sites();
stubs_write('faults', struct('kind', kind, 'name', name, 'detail', detail, ...
    'site', source, 'stack', {sites}, 'message', message));
end
