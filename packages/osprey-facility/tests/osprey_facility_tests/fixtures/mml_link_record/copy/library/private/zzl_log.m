function zzl_log(name, args, outputs)
% Write what a function of the synthetic library was handed: its name, its
% arguments and the number of outputs asked for, numbered from 1.
folder = fullfile(getenv('MML_SESSION'), 'out', 'library');
if ~isfolder(folder)
    mkdir(folder);
end
n = numel(dir(fullfile(folder, '*.json'))) + 1;
rec = struct('n', n, 'name', name, 'args', {reshape(args, 1, [])}, 'outputs', outputs);
fid = fopen(fullfile(folder, sprintf('%04d.json', n)), 'w');
fwrite(fid, uint8(mml_record_dumps(rec)), 'uint8');
fclose(fid);
end
