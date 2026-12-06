function stb_roots(harness, copy)
% A session with no observer: the stand-ins get the roots from their configuration.
config = struct();
config.folder = '${MML_SESSION}/stubs';
config.out = '${MML_SESSION}/out/stubs';
config.link = struct('name', {'lcaPut', 'lcaPutNoWait'}, 'kind', {'write', 'write_nowait'});
config.generic = {'generic'};
config.roots = struct('copy', copy, 'harness', harness);
config.exit = true;
mml_stub_arm(config);
stb_write();
end
