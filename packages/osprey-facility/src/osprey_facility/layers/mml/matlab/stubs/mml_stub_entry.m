function mml_stub_entry(info)
%MML_STUB_ENTRY The recorder of a generic-entry hit: keep the entry pending.
%
%   MML_STUB_ENTRY(INFO) is the recorder the driver names for each generic
%   entry. MML_OBSERVE_HIT calls it at the entry's first executable line
%   with INFO: breakpoint, kind, site, stack (sites, innermost first),
%   out and workspace (the stopped frame's variables, which at that line
%   are the function's inputs as evaluated).
%
%   It writes entries/NNNN.json: breakpoint, site, source (the innermost
%   site of the stack outside the MATLAB root, the generic layer, the
%   harness and the stubs: the call from hand-written code), stack and
%   inputs. When an input is a channel name that a channel rule matches,
%   every other input is recorded as that rule's credential marker. The entry is then pending at its stack depth (the number of
%   frames from the bottom of the stack). A pending entry is dropped when
%   its frame has returned: when another entry is hit at its depth or
%   above, or when a stack seen later no longer holds its file at its
%   depth. A link write joins the outermost pending entry (MML_STUB_LINK).
%
%   See also MML_STUB_LINK, MML_OBSERVE_HIT.

S = stubs_state('get');
if isempty(S.config)
    return
end
sites = reshape(cellstr(info.stack), 1, []);
depth = numel(sites);
[~, source] = stubs_sites(sites);
inputs = credential_inputs(info.workspace, S.rules);
S.pending = stubs_pending(S.pending, sites);
S.pending = S.pending([S.pending.depth] < depth);
stubs_state('set', S);
n = stubs_write('entries', struct('breakpoint', info.breakpoint, 'site', info.site, ...
    'source', source, 'stack', {sites}, 'inputs', inputs));
S = stubs_state('get');
S.pending(end + 1) = struct('n', n, 'depth', depth, 'file', stubs_file(sites{1}), ...
    'breakpoint', info.breakpoint, 'site', info.site, 'source', source, ...
    'inputs', inputs);
stubs_state('set', S);
end

function inputs = credential_inputs(inputs, rules)
% When an input names a channel that a channel rule matches, every other
% input is that rule's credential marker: the value meant for the channel.
names = fieldnames(inputs);
site = '';
channel = 0;
for k = 1:numel(names)
    v = inputs.(names{k});
    if ischar(v) && size(v, 1) == 1
        for r = 1:numel(rules)
            if ~isempty(regexp(v, rules(r).pattern, 'once'))
                site = rules(r).site;
                channel = k;
                break
            end
        end
    end
    if ~isempty(site)
        break
    end
end
if isempty(site)
    return
end
for k = 1:numel(names)
    if k ~= channel
        inputs.(names{k}) = mml_record_credential(site);
    end
end
end
