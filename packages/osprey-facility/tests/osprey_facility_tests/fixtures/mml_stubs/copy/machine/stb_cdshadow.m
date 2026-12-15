function stb_cdshadow
% A path-setting step that makes the folder holding a link entry the current folder.
cd(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'shadow'));
end
