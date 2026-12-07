function written = mml_generated_install(output, target)
%MML_GENERATED_INSTALL Write the generated data, stage and write files.
%
%   WRITTEN = MML_GENERATED_INSTALL(OUTPUT, TARGET) is the install step of
%   a configuration that has write files. It writes, from the configuration
%   folder OUTPUT, into the folder TARGET:
%
%     - the data files and the stage files, with the install step of a
%       configuration that has no write files (MML_GENERATED_INSTALL_BASE,
%       beside this file);
%     - then the write files (MML_GENERATED_WRITES).
%
%   WRITTEN is a cell column of the written paths relative to TARGET, in
%   the order written: data files, stage files, write files, each sorted.
%   So it names <copy path> per record OUTPUT/files/<copy path>.json, and
%   mmlgen/mmlgen_<stem>.mat per record OUTPUT/tables/<stem>.json and per
%   record OUTPUT/writes/<stem>.json (each also as .json.gz), and no other
%   path.
%
%   See also MML_GENERATED_INSTALL_BASE, MML_GENERATED_WRITES, MMLGEN_VALUE.

first = mml_generated_install_base(output, target);
written = [first(:); mml_generated_writes(output, target, first)];
end
