function obs_undefined
% An undefined function inside a try.
try
    obs_no_such_function(1);
catch
end
end
