function lrc_shadow
% The shadow session's entry: a file of a recorded name outside the library.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'shadow'), '-end');
mml_stub_place();
zzl_put('ZZ:M:NEVER', 1);
end
