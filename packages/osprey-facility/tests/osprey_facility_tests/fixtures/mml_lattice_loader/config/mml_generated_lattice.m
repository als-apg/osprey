function mml_generated_lattice(folder)
%MML_GENERATED_LATTICE Install the generated lattice, and nothing else.
%
%   MML_GENERATED_LATTICE(FOLDER) reads the typed records of the lattice parts
%   the generator wrote into FOLDER and sets each as the global of its name.
%   It installs neither the AO nor the AD, so a reload of the model leaves
%   every family's mode as it was.
%
%   Written by the part A generator of osprey-facility; do not edit.
%
%   See also MML_RECORD_READ, MMLGEN_LATTICE.

global THERING
THERING = mml_record_read(fullfile(folder, 'THERING.json'));
end
