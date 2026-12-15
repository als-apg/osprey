function mml_syntax_check(folders)
%MML_SYNTAX_CHECK Stop unless every .m file under the given folders parses.
%
%   MML_SYNTAX_CHECK(FOLDERS) hands each .m file under each folder of the
%   cell array FOLDERS, subfolders included, to MATLAB's own parser (PCODE,
%   written into a scratch folder that is removed again). No file is run.
%   It prints one line per file that does not parse, with the parser's
%   message (file, line and column), and then raises mml_syntax:failed. A
%   folder with no .m file raises mml_syntax:empty: a wrong folder must not
%   pass as a clean one.
%
%   A session runs this first, so a file with a syntax error stops the run
%   in seconds, not in the middle of a recording.

here = pwd;
scratch = tempname;
mkdir(scratch);
back = onCleanup(@() leave(here, scratch));
cd(scratch);
bad = cell(1, 0);
count = 0;
for k = 1:numel(folders)
    found = dir(fullfile(folders{k}, '**', '*.m'));
    if isempty(found)
        error('mml_syntax:empty', 'no .m file under %s', folders{k});
    end
    for j = 1:numel(found)
        file = fullfile(found(j).folder, found(j).name);
        count = count + 1;
        try
            pcode(file);
        catch err
            bad{end + 1} = sprintf('%s: %s', file, err.message); %#ok<AGROW>
        end
    end
end
if ~isempty(bad)
    fprintf('does not parse: %s\n', bad{:});
    error('mml_syntax:failed', '%d of %d files do not parse', numel(bad), count);
end
fprintf('mml_syntax_check: %d files parse\n', count);
end

function leave(here, scratch)
cd(here);
rmdir(scratch, 's');
end
