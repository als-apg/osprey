function mmlgen_lattice()
%MMLGEN_LATTICE The lattice function of a generated AD: install the lattice alone.
%
%   MMLGEN_LATTICE installs the generated lattice parts of the configuration
%   folder that the environment variable MMLGEN_CONFIG names, with the
%   lattice loader that folder holds (MML_GENERATED_LATTICE: each lattice
%   part as the global of its name). It installs neither the AO nor the AD.
%   A generated AD names it as its lattice function (AD.ATModel), so the
%   Middle Layer's reload of the model, which evaluates AD.ATModel, sets the
%   lattice again and leaves every family's mode as it was. The folder is on
%   the path only for the call.
%
%   Errors: mmlgen:config when MMLGEN_CONFIG names no folder with a lattice
%   loader.
%
%   See also MMLGEN_LOAD, MML_RECORD_READ.

folder = getenv('MMLGEN_CONFIG');
if isempty(folder) || ~exist(fullfile(folder, 'mml_generated_lattice.m'), 'file')
    error('mmlgen:config', 'MMLGEN_CONFIG names no folder with mml_generated_lattice.m');
end
addpath(folder);
restore = onCleanup(@() rmpath(folder));
mml_generated_lattice(folder);
end
