function obj = record_old_object(name, fields, where)
%RECORD_OLD_OBJECT The old-style object of class NAME made of the struct FIELDS.
%
%   An old-style object can be made from its struct only inside its class's
%   constructor. MATLAB's own load makes it from a MAT-file, which stores an
%   object as its struct with the class name beside it. So the struct is
%   saved to a temporary MAT-file (version 6, not compressed), the file is
%   turned into the file of an object of class NAME by setting the class of
%   the array to object and inserting the class name after the array name
%   (the MAT-file format's order), and the file is loaded. The constructor is
%   never called. The class must be on the path.
file = [tempname, '.mat'];
cleaner = onCleanup(@() remove(file));
holder.mml_record_object_value = fields;
save(file, '-struct', 'holder', '-v6');
fid = fopen(file, 'r');
bytes = fread(fid, inf, '*uint8').';
fclose(fid);

if ~isequal(char(bytes(127:128)), 'IM')
    fail('the MAT-file is not little-endian');
end
word = @(at) double(typecast(bytes(at:at + 3), 'uint32'));
% 129: the miMATRIX tag; 137: the array flags; 153: the dimensions.
if word(129) ~= 14 || word(137) ~= 6 || bytes(145) ~= 2 || word(153) ~= 5
    fail('the MAT-file does not hold one struct array');
end
at = 153 + 8 + 8 * ceil(word(157) / 8);
if word(at) ~= 1
    fail('the MAT-file has no array name where the format puts it');
end
at = at + 8 + 8 * ceil(word(at + 4) / 8);
code = uint8(name);
if numel(code) <= 4
    element = [typecast(uint32(bitor(bitshift(numel(code), 16), 1)), 'uint8'), ...
        code, zeros(1, 4 - numel(code), 'uint8')];
else
    element = [typecast(uint32([1, numel(code)]), 'uint8'), code, ...
        zeros(1, 8 * ceil(numel(code) / 8) - numel(code), 'uint8')];
end
bytes(145) = 3;
bytes(133:136) = typecast(uint32(word(133) + numel(element)), 'uint8');
bytes = [bytes(1:at - 1), element, bytes(at:end)];
fid = fopen(file, 'w');
fwrite(fid, bytes, 'uint8');
fclose(fid);

state = warning('off', 'all');
loaded = load(file);
warning(state);
obj = loaded.mml_record_object_value;
if ~strcmp(class(obj), name)
    error('mml_record:object', ...
        'the object at %s is of class %s, which is not on the path or does not take this struct', ...
        where, name);
end

    function fail(what)
        error('mml_record:object', 'cannot make the object at %s: %s', where, what);
    end
end

function remove(file)
if exist(file, 'file')
    delete(file);
end
end
