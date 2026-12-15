function obs_catch_generic
% An error raised in the generic folder, caught here.
try
    obs_gen_raise();
catch
end
end
