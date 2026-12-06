function observe_write(name, value)
%OBSERVE_WRITE Write one record of the observer under the output folder.
S = observe_state('get');
mml_record_write(fullfile(S.out, name), value);
end
