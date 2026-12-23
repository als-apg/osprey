function file = stubs_file(site)
%STUBS_FILE The file part of a site: '<copy>/m/f.m:12' is '<copy>/m/f.m'.
file = regexprep(site, ':\d+$', '');
end
