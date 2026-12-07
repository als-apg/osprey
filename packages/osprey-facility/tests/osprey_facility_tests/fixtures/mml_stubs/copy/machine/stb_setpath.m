function stb_setpath
% A path-setting step: puts a folder that holds a link entry first on the path.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'shadow'), '-begin');
end
