function obs_hang
% The hang session's entry: one caught error, then a loop that never ends.
try
    error('obs:before', 'before the hang');
catch
end
while true
end
end
