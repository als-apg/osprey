function mml_generated_path()
%MML_GENERATED_PATH Put the generated configuration's MATLAB folders on the path.
%
%   MML_GENERATED_PATH adds the folder of this file (the configuration's
%   install/ folder) and its sibling mmlgen/ (the stage files
%   mmlgen_<stem>.mat that MMLGEN_VALUE reads) to the top of the path. Run
%   it as the first statement of a session, before the Middle Layer
%   start-up, so a read during the start-up resolves.
%
%   Error mml_generated:path when the mmlgen/ folder is missing.
%
%   See also MMLGEN_VALUE, MML_GENERATED_INSTALL.

here = fileparts(mfilename('fullpath'));
stage = fullfile(fileparts(here), 'mmlgen');
if ~exist(stage, 'dir')
    error('mml_generated:path', 'no stage-file folder %s', stage);
end
addpath(here, stage, '-begin');
end
